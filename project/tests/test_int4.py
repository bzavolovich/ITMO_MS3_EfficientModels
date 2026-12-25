from fractions import Fraction

import pytest
import torch

from src.quantization.int4 import (
    Int4Weight, dequantize_torch, pack_int4, quantize_torch, unpack_int4,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")


def test_every_pair_of_signed_nibbles():
    codes = torch.arange(-8, 8, dtype=torch.int8)
    pairs = torch.cartesian_prod(codes, codes)
    packed = pack_int4(pairs)
    expected = [(int(lo) % 16) + 16 * (int(hi) % 16) for lo, hi in pairs]
    assert packed.dtype == torch.uint8 and packed.tolist() == [[x] for x in expected]
    assert torch.equal(unpack_int4(packed, 2), pairs)


def test_row_end_does_not_share_a_byte_with_the_next_row():
    codes = torch.tensor([[-1, 7, -8], [5, -6, 3]], dtype=torch.int8)
    packed = pack_int4(codes)
    assert packed.tolist() == [[0x7F, 0x08], [0xA5, 0x03]]
    assert torch.equal(unpack_int4(packed, 3), codes)


def test_ties_even_and_symmetric_endpoints():
    x = torch.tensor([[-14, -7, -5, -3, -1, 0, 1, 3, 5, 7, 14]], dtype=torch.bfloat16)
    w = quantize_torch(x, None)
    assert w.scales.dtype == torch.bfloat16 and w.scales.item() == 2
    assert unpack_int4(w.packed, 11).tolist() == [[-7, -4, -2, -2, 0, 0, 0, 2, 2, 4, 7]]


def test_round_before_converting_the_scale_to_bf16():
    # A rounded scale would turn -3.5 into a value just above or below the tie.
    x = torch.tensor([[-1.2890625, 2.578125]], dtype=torch.bfloat16)
    w = quantize_torch(x, None)
    assert w.packed.item() == 0x7C


def test_zero_group_outlier_and_partial_group():
    x = torch.tensor([[0, 0, 0, 0, 1, 2, -3, -7168, -7]], dtype=torch.bfloat16)
    w = quantize_torch(x, 4)
    assert w.scales.tolist() == [[0, 1024, 1]]
    assert w.packed.tolist() == [[0, 0, 0, 0x90, 9]]
    assert dequantize_torch(w).tolist() == [[0, 0, 0, 0, 0, 0, 0, -7168, -7]]


@pytest.mark.parametrize("group", [None, 128, 64, 32, 6])
def test_against_independent_group_loop(group):
    x = torch.randn(3, 259, generator=torch.Generator().manual_seed(2026)).bfloat16()
    w = quantize_torch(x, group)
    g = group or 259
    assert w.packed.shape == (3, 130) and (w.packed[:, -1] < 16).all()
    codes = unpack_int4(w.packed, 259)
    restored = dequantize_torch(w)
    assert restored.dtype == torch.bfloat16
    for j, block in enumerate(x.double().split(g, dim=1)):
        maxima = block.abs().amax(dim=1, keepdim=True)
        scale = maxima / 7
        # Even FP64 division by a pre-rounded scale can perturb exact half-integers.
        q = torch.tensor([
            [round(Fraction(v) / (Fraction(m.item()) / 7)) for v in row]
            for row, m in zip(block.tolist(), maxima)
        ], dtype=torch.int8)
        span = slice(j * g, (j + 1) * g)
        assert torch.equal(w.scales[:, j:j + 1], scale.bfloat16())
        assert torch.equal(codes[:, span], q)
        assert torch.equal(restored[:, span], (q.float() * scale.bfloat16()).bfloat16())


@pytest.mark.parametrize("group", [0, -2, 3, 1.5])
def test_invalid_group(group):
    with pytest.raises(ValueError):
        quantize_torch(torch.ones(1, 7, dtype=torch.bfloat16), group)


@cuda
def test_triton_sign_extension_for_all_bytes():
    from src.kernels.int4 import dequantize_triton

    packed = torch.arange(256, device="cuda").to(torch.uint8).reshape(16, 16)
    w = Int4Weight(packed, torch.ones(16, 1, device="cuda", dtype=torch.bfloat16), 32, 32)
    assert torch.equal(dequantize_triton(w), unpack_int4(packed, 32).bfloat16())


@cuda
@pytest.mark.parametrize("k,group", [
    (1, None), (17, None), (6144, None), (2048, None), (4097, None),
    (31, 32), (1025, 32), (2048, 64), (259, 128), (6144, 128), (39, 6),
])
def test_triton_matches_torch_exactly(k, group):
    from src.kernels.int4 import dequantize_triton, quantize_triton

    x = torch.randn(7, k, generator=torch.Generator().manual_seed(2026)).bfloat16()
    x[0] = 0
    x[1, -1] = -7168
    x[2, :] = torch.arange(k) % 29 - 14
    x[3, :128] = 0
    if k >= 2:
        x[4] = 0
        x[4, :2] = torch.tensor([-1.2890625, 2.578125])
    ref = quantize_torch(x, group)
    actual = quantize_triton(x.cuda(), group)
    assert torch.equal(actual.packed.cpu(), ref.packed)
    assert torch.equal(actual.scales.cpu(), ref.scales)
    assert torch.equal(dequantize_triton(actual).cpu(), dequantize_torch(ref))


def test_storage_and_errors_are_weighted_by_element_count():
    from scripts.benchmark_int4 import errors
    from scripts.summarize_int4 import aggregate, check_layer

    layers = []
    for k, diff in [(1, 1.0), (5, 4.0)]:
        w = torch.ones(2, k, dtype=torch.bfloat16)
        q = quantize_torch(w, 4)
        layer = dict(name="projection", shape=w.shape, bf16_bytes=w.nbytes,
                     packed_bytes=q.packed.nbytes, scale_bytes=q.scales.nbytes,
                     padding_bits=8, weight=errors(w + diff, w),
                     prefill=errors(w[:, :1], w[:, :1]), decode=errors(w[:, :1], w[:, :1]))
        check_layer(layer, 4, prompt=1, decode=1)
        layers.append(layer)
    result = aggregate(layers)
    assert result["weight_mae"] == (1 + 5 * 4) / 6
    assert result["weight_mse"] == (1 + 5 * 16) / 6
    assert result["padding_bits"] == 16 and result["int4_bytes"] == 8 + 12
    assert result["compression"] == 24 / 20
    with pytest.raises(ValueError, match="Incorrect storage"):
        check_layer(dict(layers[-1], scale_bytes=4), 4, prompt=1, decode=1)
