"""Check one integration scope on a real prompt, including the packed checkpoint."""

import argparse
import gc
import os
import tomllib
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.benchmark_bf16 import read_image
from scripts.benchmark_gemm import compare, fp32_reduction
from scripts.check_env import check_gpu
from src.evaluation.screenspot import DATASET, REVISION, ROOT, load_tasks
from src.profiling.run import Run
from src.quantization.int4 import dequantize_torch


class Reference(nn.Module):
    """Materialize only the current matrix for the PyTorch numerical control."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return F.linear(x, dequantize_torch(self.layer.weight_int4))


@contextmanager
def reference_layers(model, names):
    try:
        for name in names:
            model.set_submodule(name, Reference(model.get_submodule(name)))
        yield
    finally:
        for name in names:
            module = model.get_submodule(name)
            if isinstance(module, Reference):
                model.set_submodule(name, module.layer)


def probe(model, inputs, generation, gate_inputs=None):
    """Same prompt and first generated token for prefill and one cached decode step."""
    outputs = {}
    block = model.model.language_model.layers[0]

    def capture(name):
        def hook(module, args, y):
            shape = (*args[0].shape[:-1], model.config.text_config.hidden_size
                     if name == "block" else model.config.text_config.intermediate_size)
            if y.shape != shape or y.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected {name} output {y.shape} {y.dtype}")
            if name == "linear" and gate_inputs is not None:
                gate_inputs.append(args[0].cpu())
            outputs.setdefault(name, []).append(y.cpu())
        return hook

    with block.mlp.gate_proj.register_forward_hook(capture("linear")), \
            block.register_forward_hook(capture("block")):
        result = model.generate(**inputs, generation_config=generation, use_model_defaults=False,
                                max_new_tokens=2, output_logits=True, return_dict_in_generate=True)
    if len(result.logits) != 2:
        raise ValueError("Expected a prefill and a decode step")
    outputs["logits"] = [y.cpu() for y in result.logits]
    return outputs


def differences(actual, reference):
    if not torch.equal(actual["logits"][0].argmax(-1), reference["logits"][0].argmax(-1)):
        raise ValueError("Different decode inputs")
    stats = {}
    for key in ("linear", "block", "logits"):
        for phase, x, y in zip(("prefill", "decode"), actual[key], reference[key], strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Different {key} shapes or dtypes")
            diff = (x.float() - y.float()).abs()
            if not diff.isfinite().all():
                raise ValueError("Nonfinite output")
            stats[f"{key}_{phase}"] = dict(shape=list(x.shape), dtype=str(x.dtype),
                                          mae=diff.mean().item(), mse=diff.square().mean().item(),
                                          max_abs=diff.max().item())
    return stats


def answer(model, inputs, generation, processor):
    result = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
    ids = result[0, inputs["input_ids"].shape[1]:].tolist()
    return dict(ids=ids, response=processor.decode(ids, skip_special_tokens=True))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--group-size", type=int, required=True, choices=(128, 64))
    parser.add_argument("--scope", default="all", choices=("linear", "block", "mlp", "attention", "all"))
    parser.add_argument("--checkpoint", type=Path, help="Create a new file and verify reload")
    parser.add_argument("--task", default="web-0052")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from src.models.gui_owl import load_bf16, prepare
    from src.models.w4a16 import load_w4a16, quantize_model, save_checkpoint

    config = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    quant = dict(group_size=args.group_size, scope=args.scope)
    config.update(quantization=quant, dataset=DATASET, dataset_revision=REVISION,
                  task=args.task, offline=args.offline, reload=bool(args.checkpoint))
    settings = config["inference"]
    torch.set_num_threads(settings["cpu_threads"])
    task = next(t for t in load_tasks("smoke") if t.id == args.task)
    run = Run(args.results / "raw/validation", config)
    print("Validation:", args.scope, args.group_size, run.path, flush=True)
    with run.phase("device") as metrics:
        check_gpu(metrics)
    with run.phase("load", cuda=True) as metrics:
        model, processor, generation = load_bf16(config, args.offline, metrics)
    with run.phase("baseline", cuda=True) as metrics, fp32_reduction():
        inputs, info = prepare(model, processor, read_image(task), task.instruction,
                               settings["max_visual_tokens"])
        metrics.update(info)
        base = probe(model, inputs, generation)
    torch.cuda.empty_cache()
    with run.phase("quantize", cuda=True) as metrics:
        metrics.update(quantize_model(model, **quant))
        names = metrics["replaced"]
        metrics["allocated_after_bytes"] = torch.cuda.memory_allocated()
    torch.cuda.empty_cache()
    with run.phase("triton", cuda=True) as metrics, fp32_reduction():
        gate_inputs = []
        fused = probe(model, inputs, generation, gate_inputs)
        metrics["vs_bf16"] = differences(fused, base)
    with run.phase("reference", cuda=True) as metrics, fp32_reduction(), reference_layers(model, names):
        ref = probe(model, inputs, generation)
        metrics["triton_vs_reference"] = differences(fused, ref)
        metrics["reference_vs_bf16"] = differences(ref, base)
        # Attention precedes the MLP, so a fresh reference pass can change the gate input.
        # Apply the kernel tolerance only when replaying the exact same activation.
        gate = model.model.language_model.layers[0].mlp.gate_proj
        for phase, x, y in zip(("prefill", "decode"), gate_inputs, fused["linear"], strict=True):
            metrics[phase] = compare(y, gate(x.to(model.device)).cpu())
        print("Replaced:", len(names), "logits:", metrics["triton_vs_reference"]["logits_prefill"],
              flush=True)
    if args.checkpoint:
        with run.phase("save", cuda=True) as metrics:
            original = answer(model, inputs, generation, processor)
            save_checkpoint(args.checkpoint, model, config["model"], **quant)
            metrics.update(original, file_bytes=args.checkpoint.stat().st_size)
        del model, processor, generation, inputs
        gc.collect()
        torch.cuda.empty_cache()
        with run.phase("reload", cuda=True) as metrics:
            model, processor, generation = load_w4a16(config, args.offline, metrics, args.checkpoint)
        with run.phase("control", cuda=True) as metrics:
            inputs, after = prepare(model, processor, read_image(task), task.instruction,
                                    settings["max_visual_tokens"])
            with fp32_reduction():
                reloaded = probe(model, inputs, generation)
            for name in fused:
                for x, y in zip(fused[name], reloaded[name], strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            current = answer(model, inputs, generation, processor)
            if after != info or original != current:
                raise ValueError("Reload changed inputs or generated answer")
            metrics.update(current, identical=True)
            print("Reload verified:", current["response"], flush=True)
    run.data["status"] = "ok"
    run.save()


if __name__ == "__main__":
    main()
