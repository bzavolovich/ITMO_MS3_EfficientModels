"""Replace only GUI-Owl 2B decoder projections and persist their packed state."""

from pathlib import Path

import torch
from torch import nn
from transformers import AutoProcessor, GenerationConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from src.models.gui_owl import inference_components, projection_names
from src.quantization.int4 import Int4Weight
from src.quantization.linear import QuantLinear

SCOPES = ("linear", "block", "mlp", "attention", "all")
FORMAT = "gui-owl-w4a16-v1"


def targets(scope):
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope}")
    names = [name for group, name in projection_names(28)
             if scope not in ("mlp", "attention") or scope == group]
    limit = {"linear": 1, "block": 7}.get(scope)
    return names[:limit]


def check_model(model, scope, group_size):
    expected = targets(scope)
    actual = {name: m for name, m in model.named_modules() if isinstance(m, QuantLinear)}
    if set(actual) != set(expected) or any(m.group_size != group_size for m in actual.values()):
        raise ValueError("Unexpected QuantLinear replacements or group size")
    if model.lm_head.weight is not model.get_input_embeddings().weight:
        raise ValueError("Lost shared embedding weights")
    device = model.lm_head.weight.device
    if (any(p.dtype != torch.bfloat16 or p.device != device for p in model.parameters())
            or any(b.device != device for b in model.buffers())):
        raise ValueError("Expected BF16 parameters and all buffers on the same device")
    packed = sum(m.packed.nbytes for m in actual.values())
    scales = sum(m.scales.nbytes for m in actual.values())
    return dict(replaced=expected, packed_bytes=packed, scale_bytes=scales,
                weight_bytes=sum(p.nbytes for p in model.parameters()) + packed + scales,
                tied_embeddings=True)


def quantize_model(model, scope="all", group_size=128):
    """Preflight every target, then replace in place without retaining a layer list."""
    if len(model.model.language_model.layers) != 28 or group_size not in (128, 64):
        raise ValueError("Expected GUI-Owl 2B and G=128 or G=64")
    names = targets(scope)
    for name in names:
        layer = model.get_submodule(name)
        if (not isinstance(layer, nn.Linear) or layer.bias is not None
                or layer.weight.dtype != torch.bfloat16 or not layer.weight.is_contiguous()):
            raise ValueError(f"Expected a contiguous bias-free BF16 linear at {name}")
    del layer
    for name in names:
        model.set_submodule(name, QuantLinear.from_linear(model.get_submodule(name), group_size))
    return check_model(model, scope, group_size)


def save_checkpoint(path, model, spec, scope, group_size):
    check_model(model, scope, group_size)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    # Rotary frequencies are nonpersistent. A meta skeleton cannot recreate their values.
    rotary = {k: v for k, v in model.named_buffers() if k not in state}
    with path.open("xb") as f:
        torch.save(dict(format=FORMAT, spec=spec, scope=scope, group_size=group_size,
                        config=model.config.to_dict(), generation=model.generation_config.to_dict(),
                        state=state, rotary=rotary), f)


def restore_model(path, spec, scope, group_size, attention, device="cuda"):
    """Load packed weights directly. No BF16 checkpoint or re-quantization is needed."""
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (data["format"], data["spec"], data["scope"], data["group_size"]) != (
            FORMAT, spec, scope, group_size):
        raise ValueError("Incompatible W4A16 checkpoint")
    config = Qwen3VLConfig.from_dict(data["config"], attn_implementation=attention)
    state = data["state"]
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(config)
    for name in targets(scope):
        layer = model.get_submodule(name)
        packed = Int4Weight(state[name + ".packed"], state[name + ".scales"],
                            layer.in_features, group_size)
        if packed.packed.shape[0] != layer.out_features:
            raise ValueError(f"Incorrect output width for {name}")
        model.set_submodule(name, QuantLinear(packed))
    model.load_state_dict(state, strict=True, assign=True)
    for name, buf in model.named_buffers():
        if buf.is_meta:
            module, key = name.rsplit(".", 1)
            value = data["rotary"][name]
            if value.shape != buf.shape:
                raise ValueError(f"Incorrect buffer shape for {name}")
            setattr(model.get_submodule(module), key, value)
    model.tie_weights()
    model.generation_config = GenerationConfig.from_dict(data["generation"])
    model.eval().to(device)
    rotary = model.model.language_model.rotary_emb
    rotary.original_inv_freq = rotary.inv_freq
    check_model(model, scope, group_size)
    return model


def load_w4a16(config, offline, metrics, path):
    spec, settings = config["model"], config["inference"]
    if settings["dtype"] != "bfloat16" or settings["batch_size"] != 1:
        raise ValueError("W4A16 requires BF16 activations and batch_size=1")
    quant = config["quantization"]
    processor = AutoProcessor.from_pretrained(spec["id"], revision=spec["revision"],
                                              local_files_only=offline, token=False, use_fast=True)
    model = restore_model(path, spec, **quant, attention=settings["attention"])
    metrics.update(check_model(model, **quant))
    return inference_components(model, processor, settings, metrics)
