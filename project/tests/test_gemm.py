import pytest
import torch
import torch.nn.functional as F

from src.quantization.int4 import Int4Weight, dequantize_torch, pack_int4, quantize_torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")


@cuda
@pytest.mark.parametrize("group", [128, 64])
def test_signed_nibbles_group_boundaries_and_odd_tail(group):
    from src.kernels.gemm import w4a16_gemm

    # Identity selects every input column independently. Include -8 and a
    # deliberately nonzero padding nibble, unequal scales and a zero group.
    k = 2 * group + 1
    codes = (torch.arange(17 * k, device="cuda").view(17, k) % 16 - 8).to(torch.int8)
    packed = pack_int4(codes)
    packed[:, -1] |= 0xf0
    scales = torch.tensor([0.25, 3, 0.5], device="cuda", dtype=torch.bfloat16).repeat(17, 1)
    scales[0, 1] = 0
    q = Int4Weight(packed, scales, k, group)
    x = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(w4a16_gemm(x, q), dequantize_torch(q).T, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("group", [128, 64])
@pytest.mark.parametrize("m,n,k", [
    (1, 1, 1), (2, 35, 63), (16, 32, 128), (17, 65, 129), (139, 77, 259),
    (1, 2048, 2048), (8, 1024, 2048), (64, 6144, 2048), (1401, 2048, 6144),
])
def test_gemm_against_independent_reference(m, n, k, group):
    from src.kernels.gemm import bf16_gemm, w4a16_gemm

    rng = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn(m, k, generator=rng, device="cuda").bfloat16()
    weight = (torch.randn(n, k, generator=rng, device="cuda") / k**0.5).bfloat16()
    q = quantize_torch(weight, group)
    for y, w in [(bf16_gemm(x, weight), weight), (w4a16_gemm(x, q), dequantize_torch(q))]:
        expected = F.linear(x.float(), w.float()).bfloat16()
        torch.testing.assert_close(y, expected, atol=1e-3, rtol=1e-2)


@cuda
def test_reject_invalid_gemm_inputs():
    from src.kernels.gemm import bf16_gemm, w4a16_gemm

    w = torch.ones(3, 128, device="cuda", dtype=torch.bfloat16)
    q = quantize_torch(w)
    for bad in [w.cpu(), w.float(), w[:, :127], w.T.contiguous().T, w[:0], w[None]]:
        with pytest.raises(ValueError):
            w4a16_gemm(bad, q)
    with pytest.raises(ValueError, match="group size"):
        w4a16_gemm(w, quantize_torch(w, 32))
    with pytest.raises(ValueError):
        bf16_gemm(w, w.float())


@cuda
def test_fused_forward_does_not_allocate_a_full_weight():
    from src.kernels.gemm import w4a16_gemm

    w = torch.ones(2048, 2048, dtype=torch.bfloat16, device="cuda")
    q = quantize_torch(w, 128)
    x = w[:1]
    w4a16_gemm(x, q)
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = w4a16_gemm(x, q)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - initial
    assert y.nbytes <= extra < w.nbytes


def test_grid_uses_profile_and_preserves_decode():
    from scripts.benchmark_gemm import activation, row_counts

    assert row_counts(1401) == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1401, 2048]
    assert len(row_counts(1024)) == 12
    xs = [torch.tensor([[[1], [2], [3]]]), torch.tensor([[[42]]])]
    assert activation(xs, 1).tolist() == [[42]]
    assert activation(xs, 2).tolist() == [[1], [2]]
    assert activation(xs, 8).flatten().tolist() == [1, 2, 3, 1, 2, 3, 1, 2]


def test_check_is_elementwise_and_handles_bf16_rounding():
    from scripts.benchmark_gemm import compare

    ref = torch.tensor([-688, 0], dtype=torch.bfloat16)
    stats = compare(torch.tensor([-692, 0], dtype=torch.bfloat16), ref)
    assert stats["different"] == 1 and stats["max_abs"] == 4
    assert stats["worst_pair"] == [-692, -688]
    with pytest.raises(AssertionError):
        compare(torch.tensor([-688, 0.002], dtype=torch.bfloat16), ref)


def test_effective_bandwidth_and_paired_statistics():
    from scripts.benchmark_gemm import VARIANTS
    from scripts.summarize_gemm import error_stats, logical_bytes, summarize_cases

    assert logical_bytes(1, 3, 65, 64, "w4a16") == 2 * (65 + 3) + 3 * (33 + 2 * 2)
    assert logical_bytes(1, 3, 65, 64, "triton_bf16") == 2 * (65 + 3 + 65 * 3)
    err = dict(count=2048, abs_sum=0, sq_sum=0, different=0, max_abs=0, max_tolerance_ratio=0)
    with pytest.raises(ValueError):
        error_stats([dict(err, max_tolerance_ratio=1.001)])

    def case(bf16, fused):
        values = dict(error=err, first_ms=1, initial_allocated_bytes=200, peak_allocated_bytes=300,
                      peak_reserved_bytes=400)
        return dict(quantization=err, timings={
            v: dict(values, samples_us=fused if v == "w4a16" else bf16) for v in VARIANTS
        })

    cases = [case([5, 6, 7], [3, 3, 3]), case([7, 8, 9], [9, 9, 9])]
    rows = list(summarize_cases({"group_size": 128}, cases, "q_proj", 1))
    fused = next(row for row in rows if row["variant"] == "w4a16")
    assert fused["samples"] == 6 and fused["median_us"] == 6 and fused["p95_us"] == 9
    assert fused["speedup"] == 7 / 6 and fused["faster_runs"] == 1
    assert fused["effective_gbs"] == fused["logical_bytes"] / 6000
    assert fused["extra_allocated_bytes"] == 100
