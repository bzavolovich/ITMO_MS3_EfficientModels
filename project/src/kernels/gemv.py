"""Single-row BF16 activation times a row-packed INT4 matrix, without scratch."""

import torch
import triton
import triton.language as tl

from src.quantization.gemv import GemvConfig
from src.quantization.int4 import Int4Weight


@triton.jit
def _gemv(
    X,
    W,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN, BK // 2), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        x = tl.load(X + k, mask=k < K, other=0.0)
        even, odd = tl.split(tl.reshape(x, (BK // 2, 2)))
        j = i * (BK // 2) + tl.arange(0, BK // 2)
        valid = (n[:, None] < N) & (2 * j[None, :] < K)
        byte = tl.load(
            W + n[:, None] * tl.cdiv(K, 2) + j[None, :], mask=valid, other=0
        ).to(tl.int32)
        scale = tl.load(
            S + n[:, None] * tl.cdiv(K, G) + (2 * j[None, :]) // G,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        lo = ((byte & 15) ^ 8) - 8
        hi = ((byte >> 4) ^ 8) - 8
        a = (lo.to(tl.float32) * scale).to(tl.bfloat16)
        b = (hi.to(tl.float32) * scale).to(tl.bfloat16)
        acc += a.to(tl.float32) * even[None, :].to(tl.float32)
        acc += b.to(tl.float32) * odd[None, :].to(tl.float32)
    y = tl.sum(acc, axis=1)
    tl.store(Y + n, y.to(tl.bfloat16), mask=n < N)


def w4a16_gemv(
    x: torch.Tensor, weight: Int4Weight, config=GemvConfig()
) -> torch.Tensor:
    """Compute BF16 [1,N] for one token. The caller selects a tile before inference."""
    n, k, g = weight.packed.shape[0], weight.in_features, weight.group_size
    if g not in (64, 128):
        raise ValueError("W4A16 GEMV requires a group size of 64 or 128")
    if (
        x.shape != (1, k)
        or n == 0
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.is_cuda
        or x.device != weight.packed.device
    ):
        raise ValueError(
            "Expected contiguous BF16 X[1,K] and nonempty weights on the same CUDA device"
        )
    y = x.new_empty((1, n))
    with torch.cuda.device(x.device):
        _gemv[(triton.cdiv(n, config.BN),)](
            x,
            weight.packed,
            weight.scales,
            y,
            n,
            k,
            g,
            config.BN,
            config.BK,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )
    return y
