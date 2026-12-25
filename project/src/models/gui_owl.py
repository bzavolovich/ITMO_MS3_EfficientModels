"""Pinned GUI-Owl 2B, batch size one. No CPU offload or sampling."""

from collections import Counter

import torch
from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

from src.models.grounding import grounding_inputs


def projection_names(blocks):
    """Exactly the language matrices planned for INT4, excluding lm_head."""
    for i in range(blocks):
        prefix = f"model.language_model.layers.{i}"
        for name in ("gate_proj", "up_proj", "down_proj"):
            yield "mlp", f"{prefix}.mlp.{name}"
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield "attention", f"{prefix}.self_attn.{name}"


def projections(model):
    for group, name in projection_names(len(model.model.language_model.layers)):
        yield group, model.get_submodule(name)


def load_bf16(config, offline, metrics):
    spec, settings = config["model"], config["inference"]
    if settings["dtype"] != "bfloat16" or settings["batch_size"] != 1:
        raise ValueError("This baseline requires BF16 and batch_size=1")
    options = dict(revision=spec["revision"], local_files_only=offline, token=False)
    processor = AutoProcessor.from_pretrained(spec["id"], use_fast=True, **options)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        spec["id"], dtype=torch.bfloat16, attn_implementation=settings["attention"],
        use_safetensors=True, **options,
    ).eval().to("cuda")
    if any(p.device != model.device or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError("Expected all weights on the same GPU in BF16")
    if model.lm_head.weight is not model.get_input_embeddings().weight:
        raise RuntimeError("The input and output embeddings should be tied")
    return inference_components(model, processor, settings, metrics)


def inference_components(model, processor, settings, metrics):
    shapes = Counter(f"{p.out_features}x{p.in_features}" for _, p in projections(model))
    checkpoint = model.generation_config
    generation = GenerationConfig(
        do_sample=False, num_beams=1, use_cache=True, max_new_tokens=settings["max_new_tokens"],
        eos_token_id=checkpoint.eos_token_id, pad_token_id=checkpoint.pad_token_id,
        bos_token_id=checkpoint.bos_token_id,
    )
    metrics.update(
        weight_bytes=sum(p.nbytes for p in model.parameters()) + sum(
            b.nbytes for _, layer in projections(model) for b in layer.buffers()),
        projection_bytes=sum(t.nbytes for _, layer in projections(model)
                             for t in layer.state_dict().values()),
        shapes_out_in=dict(shapes), tied_embeddings=True,
        processor=type(processor).__name__, image_processor=type(processor.image_processor).__name__,
        attention_text=model.config.text_config._attn_implementation,
        attention_vision=model.config.vision_config._attn_implementation,
        generation={key: getattr(generation, key) for key in (
            "do_sample", "num_beams", "use_cache", "max_new_tokens",
            "eos_token_id", "pad_token_id", "bos_token_id",
        )},
    )
    return model, processor, generation


def prepare(model, processor, image, instruction, budget):
    inputs = grounding_inputs(processor, image, instruction, budget)
    vision = model.config.vision_config
    t, h, w = inputs.image_grid_thw[0].tolist()
    tokens = int((inputs.input_ids == model.config.image_token_id).sum())
    if not 0 < tokens == t * h * w // vision.spatial_merge_size**2 <= budget:
        raise ValueError(f"Invalid grid {(t, h, w)} or visual tokens {tokens} for budget {budget}")
    info = dict(input_wh=image.size, resized_wh=(w * vision.patch_size, h * vision.patch_size),
                visual_tokens=tokens, prompt_tokens=inputs.input_ids.shape[1])
    return inputs.to(model.device), info
