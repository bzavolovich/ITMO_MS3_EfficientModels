"""Forward-only X @ W.T for contiguous BF16 and packed GUI-Owl projections."""

import torch
import triton
import triton.language as tl

from src.quantization.int4 import Int4Weight


@triton.jit
def _gemm(
    X,
    W,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        x = tl.load(
            X + m[:, None] * K + k[None, :],
            mask=(m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        if G == 0:
            w = tl.load(
                W + n[:, None] * K + k[None, :],
                mask=(n[:, None] < N) & (k[None, :] < K),
                other=0.0,
            )
        else:
            tl.static_assert(G % BK == 0)
            scale = tl.load(
                S + n * tl.cdiv(K, G) + (i * BK) // G, mask=n < N, other=0.0
            )
            j = i * (BK // 2) + tl.arange(0, BK // 2)
            byte = tl.load(
                W + n[:, None] * tl.cdiv(K, 2) + j[None, :],
                mask=(n[:, None] < N) & (2 * j[None, :] < K),
                other=0,
            ).to(tl.int32)
            lo = ((byte & 15) ^ 8) - 8
            hi = ((byte >> 4) ^ 8) - 8
            q = tl.reshape(tl.join(lo, hi), (BN, BK))
            w = (q.to(tl.float32) * scale[:, None].to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc.to(tl.bfloat16),
        mask=(m[:, None] < M) & (n[None, :] < N),
    )


def tile_config(m):
    """Same fixed tiles for both kernels, without tuning in the timed region."""
    if m <= 16:
        return dict(BM=16, BN=32, BK=64, num_warps=2, num_stages=3)
    return dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3)


def _launch(x, w, scales, k, group):
    if (
        x.ndim != 2
        or x.shape[1] != k
        or x.numel() == 0
        or w.shape[0] == 0
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.is_cuda
        or x.device != w.device
    ):
        raise ValueError(
            "Expected contiguous nonempty BF16 X[M,K] on the weights' CUDA device"
        )
    m, n = x.shape[0], w.shape[0]
    y = x.new_empty((m, n))
    config = tile_config(m)
    grid = (triton.cdiv(n, config["BN"]), triton.cdiv(m, config["BM"]))
    with torch.cuda.device(x.device):
        _gemm[grid](x, w, scales, y, m, n, k, group, **config)
    return y


def bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 control with the same grid and FP32 accumulation as w4a16_gemm."""
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("Expected contiguous BF16 weights [N,K]")
    return _launch(x, weight, None, weight.shape[1], 0)


def w4a16_gemm(x: torch.Tensor, weight: Int4Weight) -> torch.Tensor:
    """Return BF16 [M,N] without materializing the dequantized [N,K] matrix."""
    if weight.group_size not in (64, 128):
        raise ValueError("W4A16 GEMM requires a group size of 64 or 128")
    return _launch(
        x, weight.packed, weight.scales, weight.in_features, weight.group_size
    )
