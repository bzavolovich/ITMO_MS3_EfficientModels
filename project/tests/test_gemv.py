import pytest
import torch
import torch.nn.functional as F

from src.quantization.gemv import GemvConfig, candidates
from src.quantization.int4 import Int4Weight, dequantize_torch, pack_int4, quantize_torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")


def test_gemv_search_space():
    tiles = candidates()
    assert len(tiles) == len(set(tiles)) > 1
    assert all(t.BK % 128 == 0 for t in tiles)
    for key in ("BN", "BK", "num_warps", "num_stages"):
        assert len({getattr(t, key) for t in tiles}) > 1
        with pytest.raises(ValueError):
            GemvConfig(**{key: 0})


@cuda
@pytest.mark.parametrize("group", [128, 64])
def test_gemv_nonzero_padding_zero_scale_and_signed_codes(group):
    from src.kernels.gemv import w4a16_gemv

    k = 2 * group + 1
    codes = (torch.arange(17 * k, device="cuda").view(17, k) % 16 - 8).to(torch.int8)
    packed = pack_int4(codes)
    packed[:, -1] |= 0xf0
    scales = torch.tensor([0.25, 3, 0.5], device="cuda", dtype=torch.bfloat16).repeat(17, 1)
    scales[0, 1] = 0
    q = Int4Weight(packed, scales, k, group)
    x = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    tile = GemvConfig(4, 128, 2, 1)
    out = torch.cat([w4a16_gemv(row, q, tile) for row in x.split(1)])
    torch.testing.assert_close(out, dequantize_torch(q).T, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("group", [128, 64])
@pytest.mark.parametrize("n,k", [(1, 1), (35, 63), (9, 259), (2048, 2048), (1024, 2048),
                                  (6144, 2048), (2048, 6144)])
def test_gemv_reference(n, k, group):
    from src.kernels.gemv import w4a16_gemv

    rng = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn(1, k, generator=rng, device="cuda").bfloat16()
    w = (torch.randn(n, k, generator=rng, device="cuda") / k**0.5).bfloat16()
    q = quantize_torch(w, group)
    ref = F.linear(x.float(), dequantize_torch(q).float()).bfloat16()
    torch.testing.assert_close(w4a16_gemv(x, q), ref, atol=1e-3, rtol=1e-2)


@cuda
def test_gemv_inputs_and_output_allocation():
    from src.kernels.gemv import w4a16_gemv

    w = torch.ones(2048, 2048, device="cuda", dtype=torch.bfloat16)
    q = quantize_torch(w)
    x = w[:1]
    for bad in (x.cpu(), x.float(), w[:2], x[0], w[:0], w.T[:1], x[:, :-1]):
        with pytest.raises(ValueError):
            w4a16_gemv(bad, q)
    with pytest.raises(ValueError, match="group size"):
        w4a16_gemv(x, quantize_torch(w, 32))
    w4a16_gemv(x, q)
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = w4a16_gemv(x, q)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - initial == y.nbytes


@pytest.mark.parametrize("group", [128, 64])
def test_frozen_tiles_cover_all_shapes(group):
    from scripts.benchmark_gemm import SHAPES
    from src.evaluation.screenspot import ROOT
    from src.quantization.gemv import load_tiles

    tiles = load_tiles(ROOT / "configs/gemv_3070ti.json", group)
    assert set(tiles) == {f"{n}x{k}" for n, k in SHAPES.values()}
    assert set(tiles.values()) <= set(candidates())


def test_missing_tuning_parameters_do_not_fall_back_to_defaults(tmp_path):
    from src.quantization.gemv import load_tiles

    path = tmp_path / "tiles.json"
    path.write_text('{"128": {"2048x2048": {"BN": 1}}}')
    for group in (128, 64):
        with pytest.raises(ValueError, match="incomplete"):
            load_tiles(path, group)


def test_decode_dispatch_is_opt_in_and_counts_flattened_rows(monkeypatch):
    import sys
    from types import SimpleNamespace

    from src.quantization.linear import QuantLinear

    calls = []

    def kernel(x, q, config=None):
        assert x.is_contiguous()
        calls.append((x.shape, config))
        return x.new_zeros((len(x), q.packed.shape[0]))

    monkeypatch.setitem(sys.modules, "src.kernels.gemm", SimpleNamespace(w4a16_gemm=kernel))
    monkeypatch.setitem(sys.modules, "src.kernels.gemv", SimpleNamespace(w4a16_gemv=kernel))
    layer = QuantLinear(quantize_torch(torch.ones(7, 5, dtype=torch.bfloat16)))
    x = torch.ones(2, 1, 10, dtype=torch.bfloat16)[..., ::2]
    layer(x[:1])
    layer.gemv_config = tile = GemvConfig()
    for shape in [(5,), (1, 5), (1, 1, 5)]:
        assert layer(x[:1].view(shape)).shape == (*shape[:-1], 7)
    assert layer(x).shape == (2, 1, 7)
    assert calls == [((1, 5), None)] + [((1, 5), tile)] * 3 + [((2, 5), None)]
    assert set(layer.state_dict()) == {"packed", "scales"}


def test_selection_uses_median_and_checks_winner(monkeypatch):
    from pathlib import Path

    from scripts import summarize_gemv

    tiles = candidates()[:2]
    grid = [vars(tile) for tile in tiles]
    times = {str(i): dict(samples_us=s, first_ms=1, error=dict(max_tolerance_ratio=0))
             for i, s in enumerate(([6, 6, 6], [2, 2, 90]))}
    case = dict(timings=times, winner="1", tile=grid[1])
    cases = {name: case for name in summarize_gemv.SHAPES}

    def read(path):
        return ("same",), int(path.stem), dict(grid=grid), cases, {}, 3

    monkeypatch.setattr(summarize_gemv, "read_run", read)
    monkeypatch.setattr(summarize_gemv, "candidates", lambda: tiles)
    paths = [Path("128.json"), Path("64.json")]
    table, rows, _ = summarize_gemv.select_tiles(paths)
    assert sum(row["selected"] for row in rows) == 8
    assert table[128]["2048x2048"] == grid[1]
    case["winner"] = "0"
    with pytest.raises(ValueError, match="winner"):
        summarize_gemv.select_tiles(paths)
