"""Measure one INT4 scheme on all 196 GUI-Owl language projections on CUDA."""

import argparse
import hashlib
import os
import tomllib
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.benchmark_bf16 import read_image
from scripts.check_env import check_gpu
from src.evaluation.screenspot import DATASET, REVISION, ROOT, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.profiling.run import Run
from src.profiling.summary import distribution
from src.quantization.int4 import dequantize_torch, quantize_torch


def benchmark(run, backend, quantize, weights):
    config = run.data["config"]

    def pack_all():
        return [quantize(w, config["group_size"]) for w in weights]

    torch.cuda.empty_cache()
    with run.phase(f"first_{backend}", cuda=True):
        pack_all()  # Includes any JIT compilation and cache initialization.
    with run.phase(f"warmup_{backend}", cuda=True):
        for _ in range(config["warmup"]):
            pack_all()
    with run.phase(f"quantize_{backend}", cuda=True) as metrics:
        metrics["free_bytes_before"] = torch.cuda.mem_get_info()[0]
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(config["repeats"]):
            start.record()
            packed = pack_all()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
            del packed
        metrics.update(samples_ms=samples, time_ms=distribution(samples))
        print(backend, metrics["time_ms"], flush=True)


def capture(model, processor, generation, layers, task, budget, metrics):
    """Keep the real inputs to each layer from one unmodified BF16 generation."""
    from src.models.gui_owl import prepare

    inputs, info = prepare(model, processor, read_image(task), task.instruction, budget)
    activations = {layer: [] for _, layer in layers}

    def save_input(layer, args):
        activations[layer].append(args[0].clone())

    with ExitStack() as hooks:
        for layer in activations:
            hooks.enter_context(layer.register_forward_pre_hook(save_input))
        output = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
    tokens = output[0, info["prompt_tokens"]:].tolist()
    metrics.update(info, generated_ids=tokens, response=processor.decode(tokens, skip_special_tokens=True))
    rows = [info["prompt_tokens"]] + [1] * (len(tokens) - 1)
    if len(tokens) < 2 or len(activations) != 196:
        raise RuntimeError("Expected 196 distinct projections and at least one decode step")
    for layer, xs in activations.items():
        if ([x.shape for x in xs] != [(1, m, layer.in_features) for m in rows]
                or any(x.dtype != torch.bfloat16 for x in xs)):
            raise RuntimeError("Unexpected BF16 projection inputs")
    return activations


def errors(actual, baseline):
    delta = actual.float() - baseline.float()
    return dict(count=delta.numel(), abs_sum=delta.abs().sum(dtype=torch.float64).item(),
                sq_sum=delta.square().sum(dtype=torch.float64).item())


def validate_layer(name, layer, xs, group):
    from src.kernels.int4 import dequantize_triton, quantize_triton

    w = layer.weight
    ref, test = quantize_torch(w, group), quantize_triton(w, group)
    restored = dequantize_triton(test)
    for field, a, b in (("packed", test.packed, ref.packed), ("scales", test.scales, ref.scales),
                        ("restored", restored, dequantize_torch(ref))):
        if not torch.equal(a, b):
            raise RuntimeError(f"{name}: {field} differs in {(a != b).sum().item()} entries")

    def replay(inputs, weight):
        # Preserve M=1 for each decode GEMV. Concatenate only after applying the layer.
        return torch.cat([F.linear(x, weight, layer.bias) for x in inputs], dim=1)

    return dict(
        name=name, shape=list(w.shape), bf16_bytes=w.nbytes, packed_bytes=test.packed.nbytes,
        scale_bytes=test.scales.nbytes, padding_bits=test.packed.nbytes * 8 - w.numel() * 4,
        weight=errors(restored, w),
        prefill=errors(replay(xs[:1], restored), replay(xs[:1], w)),
        decode=errors(replay(xs[1:], restored), replay(xs[1:], w)),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", choices=("row", "128", "64", "32"), required=True)
    parser.add_argument("--task", default="web-0052", help="An ID from the smoke split")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("Need at least one warmup and one measured pass")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    task = next((t for t in load_tasks("smoke") if t.id == args.task), None)
    if task is None:
        parser.error(f"{args.task} is not in smoke")
    config = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    group = None if args.group_size == "row" else int(args.group_size)
    config.update(group_size=group, warmup=args.warmup, repeats=args.repeats, offline=args.offline,
                  dataset=DATASET, dataset_revision=REVISION, task=task.id, screen_id=task.screen_id,
                  prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest())
    torch.set_num_threads(config["inference"]["cpu_threads"])
    run = Run(args.results / "raw/int4", config)
    print("Run:", run.path, args.group_size, flush=True)
    with run.phase("device") as metrics:
        check_gpu(metrics)
    with run.phase("load", cuda=True) as metrics:
        from src.kernels.int4 import quantize_triton
        from src.models.gui_owl import load_bf16, projections

        model, processor, generation = load_bf16(config, args.offline, metrics)
        layers = list(projections(model))
        names = {module: name for name, module in model.named_modules()}
        weights = [layer.weight for _, layer in layers]
    benchmark(run, "torch", quantize_torch, weights)
    benchmark(run, "triton", quantize_triton, weights)
    torch.cuda.empty_cache()
    with run.phase("capture", cuda=True) as metrics:
        xs = capture(model, processor, generation, layers, task,
                     config["inference"]["max_visual_tokens"], metrics)
    with run.phase("verify", cuda=True) as metrics:
        metrics["layers"] = []
        for family, layer in layers:
            row = validate_layer(names[layer], layer, xs.pop(layer), group)
            metrics["layers"].append(dict(family=family, **row))
        metrics["exact_matches"] = len(metrics["layers"])
    run.data["status"] = "ok"
    run.save()
    print("Exact matches:", metrics["exact_matches"])


if __name__ == "__main__":
    main()
