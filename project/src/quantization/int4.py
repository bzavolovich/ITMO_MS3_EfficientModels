"""Symmetric weight-only INT4. Matrices are [out_features, in_features]."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Int4Weight:
    packed: torch.Tensor  # uint8 [N, ceil(K / 2)], even k in low nibble
    scales: torch.Tensor  # bfloat16 [N, ceil(K / G)]
    in_features: int
    group_size: int

    def __post_init__(self):
        k, g = self.in_features, self.group_size
        if k <= 0 or g <= 0 or (g < k and g % 2):
            raise ValueError("Invalid INT4 group or row width")
        if (self.packed.ndim != 2 or self.packed.shape[1] != (k + 1) // 2
                or self.scales.shape != (self.packed.shape[0], (k + g - 1) // g)
                or self.packed.dtype != torch.uint8 or self.scales.dtype != torch.bfloat16
                or self.packed.device != self.scales.device
                or not self.packed.is_contiguous() or not self.scales.is_contiguous()):
            raise ValueError("Invalid packed INT4 buffers")


def group_width(weight, group_size):
    if weight.ndim != 2 or weight.numel() == 0 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected a nonempty BF16 weight matrix")
    if group_size is None:
        return weight.shape[1]
    if type(group_size) is not int or group_size <= 0 or group_size % 2:
        raise ValueError("Use a positive even group size or None for row-wise quantization")
    return group_size


def pack_int4(codes):
    """Pack signed int8 codes in [-8, 7] as two's complement, padding each row separately."""
    if codes.ndim != 2 or codes.dtype != torch.int8:
        raise ValueError("Expected an int8 matrix")
    if codes.shape[1] % 2:
        codes = F.pad(codes, (0, 1))
    return ((codes[:, 0::2] & 15) | (codes[:, 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed, in_features):
    """Sign-extend both nibbles and discard only the optional last high nibble."""
    if (packed.ndim != 2 or packed.dtype != torch.uint8 or in_features < 1
            or packed.shape[1] != (in_features + 1) // 2):
        raise ValueError("Expected a uint8 matrix with ceil(in_features / 2) columns")
    signed = packed.to(torch.int8)
    pairs = torch.stack(((signed << 4) >> 4, signed >> 4), dim=-1)
    return pairs.flatten(1)[:, :in_features]


@torch.no_grad()
def quantize_torch(weight, group_size=128):
    """Use FP32 for rounding, convert only the stored scales to BF16."""
    g = group_width(weight, group_size)
    n, k = weight.shape
    x = weight.float()
    if k % g:
        x = F.pad(x, (0, -k % g))
    x = x.view(n, -1, g)
    amax = x.abs().amax(dim=-1)
    divisor = torch.where(amax == 0, 1.0, amax)
    # 7*x/amax avoids rounding the scale before ties-to-even rounding of codes.
    codes = (x * 7.0 / divisor.unsqueeze(-1)).round_().clamp_(-7, 7).to(torch.int8)
    packed = pack_int4(codes.flatten(1)[:, :k])
    return Int4Weight(packed, (amax / 7.0).bfloat16(), k, g)


def dequantize_torch(weight):
    k, g = weight.in_features, weight.group_size
    codes = unpack_int4(weight.packed, k)
    scales = weight.scales.repeat_interleave(g, dim=1)[:, :k]
    return (codes.float() * scales.float()).bfloat16()
