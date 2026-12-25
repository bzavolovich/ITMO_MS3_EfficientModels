"""Inference-only linear layer for bias-free BF16 projections."""

import torch
from torch import nn

from src.quantization.gemv import GemvConfig
from src.quantization.int4 import Int4Weight


class QuantLinear(nn.Module):
    def __init__(self, weight: Int4Weight):
        super().__init__()
        if weight.group_size not in (128, 64):
            raise ValueError("QuantLinear requires G=128 or G=64")
        self.in_features = weight.in_features
        self.out_features = weight.packed.shape[0]
        self.group_size = weight.group_size
        self.gemv_config: GemvConfig | None = None
        self.register_buffer("packed", weight.packed)
        self.register_buffer("scales", weight.scales)
        self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer: nn.Linear, group_size: int = 128):
        if layer.bias is not None:
            raise ValueError("Only bias-free projections are supported")
        from src.kernels.int4 import quantize_triton

        return cls(quantize_triton(layer.weight, group_size)).eval()

    @property
    def weight_int4(self):
        return Int4Weight(self.packed, self.scales, self.in_features, self.group_size)

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.in_features or x.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 input [..., {self.in_features}]")
        flat = x.reshape(-1, self.in_features).contiguous()
        if flat.shape[0] == 1 and self.gemv_config is not None:
            from src.kernels.gemv import w4a16_gemv

            y = w4a16_gemv(flat, self.weight_int4, self.gemv_config)
        else:
            from src.kernels.gemm import w4a16_gemm

            y = w4a16_gemm(flat, self.weight_int4)
        return y.view(*x.shape[:-1], self.out_features)
