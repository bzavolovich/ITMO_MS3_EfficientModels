"""Benchmark one INT4 group size on real BF16 activations from GUI-Owl 2B."""

import argparse
import hashlib
import os
import tomllib
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from scripts.benchmark_int4 import capture, errors
from scripts.check_env import check_gpu
from src.evaluation.screenspot import DATASET, REVISION, ROOT, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.profiling.run import Run
from src.quantization.gemv import candidates, load_tiles
from src.quantization.int4 import dequantize_torch

SHAPES = {"q_proj": (2048, 2048), "k_proj": (1024, 2048),
          "gate_proj": (6144, 2048), "down_proj": (2048, 6144)}
VARIANTS = ("torch_bf16", "triton_bf16", "torch_dequant", "triton_dequant", "w4a16")
DECODE_VARIANTS = ("torch_bf16", "w4a16", "gemv")
TOLERANCE = dict(atol=1e-3, rtol=1e-2)


def row_counts(prompt):
    return sorted({2**i for i in range(12)} | {prompt})


def activation(xs, m):
    """Use the first decode step for M=1, otherwise a prefix of the tiled prompt."""
    if m == 1:
        return xs[1][0].contiguous()
    prompt = xs[0][0]
    if m > len(prompt):
        prompt = prompt.repeat((m + len(prompt) - 1) // len(prompt), 1)
    return prompt[:m].contiguous()


def compare(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("Unexpected projection output shape or dtype")
    diff = (actual.float() - reference.float()).abs()
    limit = TOLERANCE["atol"] + TOLERANCE["rtol"] * reference.float().abs()
    ratio = (diff / limit).amax().item()
    if not ratio <= 1:
        torch.testing.assert_close(actual.float(), reference.float(), **TOLERANCE)
        raise ValueError(f"Nonfinite or excessive error ratio {ratio}")
    worst = diff.argmax().item()
    return dict(**errors(actual, reference), max_abs=diff.flatten()[worst].item(),
                worst_pair=[actual.flatten()[worst].item(), reference.flatten()[worst].item()],
                different=diff.count_nonzero().item(), max_tolerance_ratio=ratio)


@contextmanager
def fp32_reduction():
    """Match tl.dot for validation without changing the native BF16 timing."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    try:
        matmul.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def measure(variants, references, cache, config):
    """Separate first invocation, validation and peak memory from timed samples."""
    results = {}
    for name, fn in variants.items():
        torch.cuda.synchronize()
        start = perf_counter()
        y = fn()
        torch.cuda.synchronize()
        first_ms = (perf_counter() - start) * 1000
        error = compare(y, references[name])
        del y
        for _ in range(config["warmup"]):
            fn()
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        results[name] = dict(first_ms=first_ms, error=error, initial_allocated_bytes=initial,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(), samples_us=[])

    # Rotate the starting method to spread clock drift. The cache sweep is
    # ordered on the same stream, outside the start/end pair for every call.
    names = list(variants)
    events = []
    for i in range(config["repeats"]):
        j = i % len(names)
        for name in names[j:] + names[:j]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            cache.zero_()
            start.record()
            variants[name]()
            end.record()
            events.append((name, start, end))
    torch.cuda.synchronize()
    for name, start, end in events:
        results[name]["samples_us"].append(start.elapsed_time(end) * 1000)
    return results


def benchmark_case(x, w, q, restored, cache, config):
    from src.kernels.gemm import bf16_gemm, tile_config, w4a16_gemm
    from src.kernels.int4 import dequantize_triton

    variants = {
        "torch_bf16": lambda: F.linear(x, w),
        "triton_bf16": lambda: bf16_gemm(x, w),
        "torch_dequant": lambda: F.linear(x, dequantize_torch(q)),
        "triton_dequant": lambda: F.linear(x, dequantize_triton(q)),
        "w4a16": lambda: w4a16_gemm(x, q),
    }
    original = F.linear(x, w)
    reference = F.linear(x, restored)
    # The two reconstruction paths must reproduce F.linear in its measured
    # mode. The custom GEMMs use FP32 accumulation even if cuBLAS can use BF16.
    with fp32_reduction():
        refs = dict(torch_bf16=original, triton_bf16=F.linear(x, w),
                    torch_dequant=reference, triton_dequant=reference,
                    w4a16=F.linear(x, restored))
    return dict(m=len(x), tile=tile_config(len(x)), quantization=errors(reference, original),
                timings=measure(variants, refs, cache, config))


def benchmark_decode(x, w, q, restored, cache, config, tiles):
    """Tune on a separate run or time a frozen tile against both baselines."""
    from src.kernels.gemm import tile_config, w4a16_gemm
    from src.kernels.gemv import w4a16_gemv

    with fp32_reduction():
        ref = F.linear(x, restored)
    if tiles is None:
        grid = candidates()
        variants = {str(i): partial(w4a16_gemv, x, q, tile) for i, tile in enumerate(grid)}
        timings = measure(variants, dict.fromkeys(variants, ref), cache, config)
        winner = min(timings, key=lambda i: median(timings[i]["samples_us"]))
        return dict(m=1, timings=timings, winner=winner, tile=vars(grid[int(winner)]))

    tile = tiles[f"{w.shape[0]}x{w.shape[1]}"]
    variants = dict(torch_bf16=lambda: F.linear(x, w), w4a16=lambda: w4a16_gemm(x, q),
                    gemv=lambda: w4a16_gemv(x, q, tile))
    original = F.linear(x, w)
    refs = dict(torch_bf16=original, w4a16=ref, gemv=ref)
    return dict(m=1, tile=vars(tile), gemm_tile=tile_config(1),
                quantization=errors(ref, original), timings=measure(variants, refs, cache, config))


def benchmark(run, layers, xs, tiles=None):
    from src.kernels.int4 import quantize_triton

    config = run.data["config"]
    with run.phase("pack", cuda=True) as metrics:
        selected = {}
        for name, layer in layers.items():
            short = name.split(".")[-1]
            if short not in SHAPES or f".layers.{config['block']}." not in name:
                continue
            if layer.weight.shape != SHAPES[short] or layer.bias is not None:
                raise ValueError(f"Unexpected shape or bias in {name}")
            selected[short] = (layer, quantize_triton(layer.weight, config["group_size"]))
        if selected.keys() != SHAPES.keys():
            raise ValueError("Missing GUI-Owl benchmark projection")
        metrics["packed_with_scales_bytes"] = sum(q.packed.nbytes + q.scales.nbytes
                                                 for _, q in selected.values())
    cache = torch.empty(config["cache_bytes"], device="cuda", dtype=torch.uint8)
    for short, (layer, q) in selected.items():
        # measure() resets allocator counters individually for each variant.
        with run.phase(short) as metrics:
            restored = dequantize_torch(q)
            digest = hashlib.sha256()
            for tensor in (layer.weight, *xs[layer][:2]):
                digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
            metrics.update(free_bytes_before=torch.cuda.mem_get_info()[0], cases=[],
                           inputs_sha256=digest.hexdigest())
            if "gemv" in config:
                case = benchmark_decode(activation(xs[layer], 1), layer.weight, q, restored,
                                        cache, config, tiles)
                metrics["cases"].append(case)
                times = case["timings"]
                names = [case["winner"]] if "winner" in case else DECODE_VARIANTS
                medians = {name: round(median(times[name]["samples_us"]), 3) for name in names}
                print(short, case["tile"], "median (us)", medians, flush=True)
            else:
                for m in row_counts(xs[layer][0].shape[1]):
                    x = activation(xs[layer], m)
                    metrics["cases"].append(benchmark_case(x, layer.weight, q, restored, cache, config))
                print(short, len(metrics["cases"]), "sizes checked", flush=True)


def verify_layer(layer, inputs, group, tiles=None):
    """Replay every recorded call independently, preserving one-row decode."""
    from src.kernels.gemm import w4a16_gemm
    from src.kernels.int4 import quantize_triton

    q = quantize_triton(layer.weight, group)
    restored = dequantize_torch(q)

    def check(steps, kernel):
        actual = torch.cat([kernel(x[0].contiguous(), q) for x in steps])
        reference = torch.cat([F.linear(x[0], restored) for x in steps])
        return compare(actual, reference)

    shape = list(layer.weight.shape)
    if tiles is not None:
        from src.kernels.gemv import w4a16_gemv

        tile = tiles[f"{shape[0]}x{shape[1]}"]
        return dict(shape=shape, decode=check(inputs[1:], partial(w4a16_gemv, config=tile)))
    return dict(shape=shape, prefill=check(inputs[:1], w4a16_gemm), decode=check(inputs[1:], w4a16_gemm))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, choices=(128, 64), required=True)
    parser.add_argument("--task", default="web-0052")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=101)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fp32-reduction", action="store_true",
                      help="Also forbid reduced-precision reductions in timed PyTorch calls")
    mode.add_argument("--tune-gemv", action="store_true", help="Search GEMV tiles at M=1 only")
    mode.add_argument("--gemv-config", type=Path, help="Compare frozen GEMV tiles, GEMM and BF16 at M=1")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("Expected positive warmup and repeats")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    task = next((task for task in load_tasks("smoke") if task.id == args.task), None)
    if task is None:
        parser.error("Choose an ID from smoke")

    config = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    config.update(group_size=args.group_size, warmup=args.warmup, repeats=args.repeats,
                  offline=args.offline, dataset=DATASET, dataset_revision=REVISION,
                  task=task.id, screen_id=task.screen_id, block=14, cache_bytes=128 * 2**20,
                  prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                  tolerance=TOLERANCE, allow_bf16_reduced_precision_reduction=not args.fp32_reduction)
    torch.set_num_threads(config["inference"]["cpu_threads"])
    directory, tiles = "gemm", None
    if args.tune_gemv:
        directory = "gemv_tuning"
        config["gemv"] = dict(grid=[vars(t) for t in candidates()])
    elif args.gemv_config:
        directory = "gemv"
        tiles = load_tiles(args.gemv_config, args.group_size)
        config["gemv"] = dict(tiles={k: vars(t) for k, t in tiles.items()})
    run = Run(args.results / "raw" / directory, config)
    print("Run:", run.path, "G =", args.group_size, flush=True)
    with run.phase("device") as metrics:
        check_gpu(metrics)
    with run.phase("load", cuda=True) as metrics:
        from src.models.gui_owl import load_bf16, projections

        model, processor, generation = load_bf16(config, args.offline, metrics)
        modules = list(projections(model))
        names = {layer for _, layer in modules}
        layers = {name: layer for name, layer in model.named_modules() if layer in names}
    with run.phase("capture", cuda=True) as metrics:
        xs = capture(model, processor, generation, modules, task,
                     config["inference"]["max_visual_tokens"], metrics)
    # Change only the isolated projections, never the BF16 capture.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not args.fp32_reduction
    torch.cuda.empty_cache()
    benchmark(run, layers, xs, tiles)
    if not args.tune_gemv:
        with run.phase("verify", cuda=True) as metrics, fp32_reduction():
            metrics["layers"] = {}
            for name, layer in layers.items():
                metrics["current_layer"] = name
                metrics["layers"][name] = verify_layer(layer, xs.pop(layer), args.group_size, tiles)
            del metrics["current_layer"]
        print("Verified", len(layers), "projections", flush=True)
    run.data["status"] = "ok"
    run.save()


if __name__ == "__main__":
    main()
