"""CUDA kernels for the row-major format in src.quantization.int4."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from src.quantization.int4 import Int4Weight, group_width


@triton.jit
def _quantize_pack(
    W, P, S, K: tl.constexpr, G: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    group = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    i = tl.arange(0, BLOCK)
    k = group[:, None] * G + i[None, :]
    valid = (k < K) & (i[None, :] < G)
    x = tl.load(W + row * K + k, mask=valid, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    divisor = tl.where(amax == 0.0, 1.0, amax)
    q = libdevice.rint(tl.div_rn(x * 7.0, divisor[:, None]))
    bits = tl.clamp(q, -7.0, 7.0).to(tl.int32) & 15
    lo, hi = tl.split(tl.reshape(bits, (GROUPS, BLOCK // 2, 2)))
    j = tl.arange(0, BLOCK // 2)
    even = group[:, None] * G + 2 * j[None, :]
    dst = P + row * ((K + 1) // 2) + even // 2
    tl.store(dst, lo | (hi << 4), mask=(even < K) & (2 * j[None, :] < G))
    tl.store(S + row * tl.cdiv(K, G) + group, amax / 7.0, mask=group * G < K)


def quantize_triton(weight, group_size=128):
    g = group_width(weight, group_size)
    if not weight.is_cuda or not weight.is_contiguous():
        raise ValueError("Expected a contiguous CUDA matrix")
    n, k = weight.shape
    block = max(2, triton.next_power_of_2(g))
    groups = max(1, 1024 // block)
    packed = torch.empty(
        (n, triton.cdiv(k, 2)), dtype=torch.uint8, device=weight.device
    )
    scales = weight.new_empty((n, triton.cdiv(k, g)))
    grid = (n, triton.cdiv(scales.shape[1], groups))
    with torch.cuda.device(weight.device):
        _quantize_pack[grid](weight, packed, scales, k, g, groups, block)
    return Int4Weight(packed, scales, k, g)


@triton.jit
def _dequantize(P, S, W, K: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    byte = tl.load(P + row * ((K + 1) // 2) + k // 2, mask=k < K, other=0).to(tl.int32)
    nibble = (byte >> (4 * (k % 2))) & 15
    q = (nibble ^ 8) - 8
    scale = tl.load(S + row * tl.cdiv(K, G) + k // G, mask=k < K, other=0.0)
    tl.store(W + row * K + k, q.to(tl.float32) * scale.to(tl.float32), mask=k < K)


def dequantize_triton(weight):
    if not weight.packed.is_cuda:
        raise ValueError("Expected packed weights on CUDA")
    n, k = weight.packed.shape[0], weight.in_features
    out = weight.scales.new_empty((n, k))
    block = 1024
    with torch.cuda.device(out.device):
        _dequantize[(n, triton.cdiv(k, block))](
            weight.packed,
            weight.scales,
            out,
            k,
            weight.group_size,
            block,
        )
    return out
