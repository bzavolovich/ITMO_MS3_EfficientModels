"""Single-stream, batch-one Qwen3-VL decode for the pinned Transformers version."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
)


class DecodeBlock(nn.Module):

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.graphs = None
        self.steps = 0
        self.eval()

    def project(self, hidden, cos, sin):
        attn = self.block.self_attn
        x = self.block.input_layernorm(hidden)
        shape = (1, 1, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def finish(self, hidden, attention):
        x = hidden + self.block.self_attn.o_proj(attention)
        return x + self.block.mlp(self.block.post_attention_layernorm(x))

    def capture(self, stream, pool):
        attn = self.block.self_attn
        ref = self.block.input_layernorm.weight
        self.hidden = ref.new_zeros((1, 1, self.block.hidden_size))
        self.attention = torch.zeros_like(self.hidden)
        self.cos = ref.new_ones((1, 1, attn.head_dim))
        self.sin = torch.zeros_like(self.cos)
        for _ in range(3):
            self.project(self.hidden, self.cos, self.sin)
            self.finish(self.hidden, self.attention)
        before, after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(before, pool=pool, stream=stream):
            self.qkv = self.project(self.hidden, self.cos, self.sin)
        with torch.cuda.graph(after, pool=pool, stream=stream):
            self.output = self.finish(self.hidden, self.attention)
        self.graphs = before, after

    def forward(self, hidden_states, **kwargs):
        cache = kwargs.get("past_key_values")
        if (
            hidden_states.shape[:2] != (1, 1)
            or not isinstance(cache, DynamicCache)
            or self.training
            or torch.is_grad_enabled()
        ):
            return self.block(hidden_states, **kwargs)
        self.steps += 1
        attn = self.block.self_attn
        cos, sin = kwargs["position_embeddings"]
        if self.graphs is None:
            q, k, v = self.project(hidden_states, cos, sin)
        else:
            self.hidden.copy_(hidden_states)
            self.cos.copy_(cos)
            self.sin.copy_(sin)
            self.graphs[0].replay()
            q, k, v = self.qkv
        position = dict(cos=cos, sin=sin, cache_position=kwargs["cache_position"])
        k, v = cache.update(k, v, attn.layer_idx, position)
        y, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](
            attn,
            q,
            k,
            v,
            kwargs.get("attention_mask"),
            dropout=0.0,
            scaling=attn.scaling,
        )
        y = y.reshape_as(hidden_states)
        if self.graphs is None:
            return self.finish(hidden_states, y)
        self.attention.copy_(y)
        self.graphs[1].replay()
        return self.output


@torch.inference_mode()
def prepare_decode(model, mode):
    language = model.model.language_model
    if (
        mode not in ("split", "graph")
        or model.training
        or language.config._attn_implementation != "sdpa"
        or any(isinstance(block, DecodeBlock) for block in language.layers)
    ):
        raise ValueError("Expected a fresh SDPA model in eval mode")
    layers = nn.ModuleList(DecodeBlock(block) for block in language.layers).eval()
    if mode == "graph":
        with torch.cuda.device(model.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                pool = torch.cuda.graph_pool_handle()
                for layer in layers:
                    layer.capture(stream, pool)
            torch.cuda.current_stream().wait_stream(stream)
    language.layers = layers
    return dict(blocks=len(layers), graphs=2 * len(layers) if mode == "graph" else 0)
