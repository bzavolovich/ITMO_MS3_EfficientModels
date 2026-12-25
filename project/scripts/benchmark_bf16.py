"""Benchmark GUI-Owl 2B in BF16 or from a packed W4A16 checkpoint."""

import argparse
import gc
import hashlib
import json
import os
import tomllib
from pathlib import Path

import torch
from PIL import Image

from scripts.check_env import check_gpu
from src.evaluation.screenspot import DATASET, REVISION, ROOT, SPLITS, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.profiling.run import Run
from src.profiling.summary import aggregate
from src.quantization.gemv import load_tiles
from src.quantization.linear import QuantLinear


def read_image(task):
    with Image.open(task.image_path()) as source:
        image = source.convert("RGB")
    if image.size != (task.width, task.height):
        raise ValueError(f"Image size mismatch for {task.id}")
    return image


def measure_pass(timer, tasks, budget, path):
    rows = []
    with path.open("x") as file:
        for i, task in enumerate(tasks, 1):
            image = read_image(task)
            try:
                result = timer.measure(image, task.instruction, budget)
            except torch.cuda.OutOfMemoryError as exc:
                result = {"status": "oom", "error": str(exc), "failed_phase": "inference"}
            if result["status"] == "oom":
                gc.collect()
                torch.cuda.empty_cache()
            row = {"id": task.id, **result}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
            if i == 1 or i % 10 == 0 or i == len(tasks):
                print(f"{path.name} {i}/{len(tasks)} {task.id} {row['status']} "
                      f"{row.get('action_ms', 0):.1f} ms", flush=True)
    return rows


@torch.inference_mode()
def warm_kernels(model):
    """Cover decode and both Triton alignment specializations for prefill."""
    shapes = set()
    for layer in model.modules():
        if isinstance(layer, QuantLinear):
            shape = (layer.out_features, layer.in_features)
            if shape not in shapes:
                for m in (1, 32, 33):
                    layer(layer.scales.new_zeros((m, layer.in_features)))
                shapes.add(shape)
    return sorted(shapes)


@torch.inference_mode()
def decode_control(model, processor, generation, task, budget):
    from src.models.gui_owl import prepare

    inputs, _ = prepare(model, processor, read_image(task), task.instruction, budget)
    result = model.generate(**inputs, generation_config=generation, use_model_defaults=False,
                            return_dict_in_generate=True, output_logits=True)
    return result.sequences.cpu(), torch.stack(result.logits).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="smoke")
    parser.add_argument("--task", help="Restrict the run to this ID in the selected split")
    parser.add_argument("--budget", type=int, help="Maximum visual tokens")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--profile", action="store_true", help="Export paired traces for Perfetto")
    trace.add_argument("--trace-decode", action="store_true", help="Trace CUDA only, including graph replay")
    parser.add_argument("--decode-mode", choices=("eager", "split", "graph"), default="eager",
                        help="Original model, two eager regions around SDPA, or CUDA Graph replay")
    parser.add_argument("--checkpoint", type=Path, help="Packed W4A16 checkpoint instead of BF16")
    parser.add_argument("--group-size", type=int, choices=(128, 64))
    parser.add_argument("--gemv-config", type=Path, help="Use tuned GEMV for single-token W4A16 calls")
    parser.add_argument("--scope", choices=("mlp", "attention", "all"), default="all")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("At least one warmup and one measured pass are required")
    if (args.profile or args.trace_decode) and not args.task:
        parser.error("Choose the task to profile with --task")
    if args.profile and args.decode_mode != "eager":
        parser.error("Use --trace-decode for split or graph mode")
    if bool(args.checkpoint) != bool(args.group_size) or (not args.checkpoint and args.scope != "all"):
        parser.error("Use --checkpoint and --group-size together for W4A16")
    if args.gemv_config and not args.checkpoint:
        parser.error("--gemv-config requires a W4A16 checkpoint")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # huggingface_hub reads HF_HUB_OFFLINE when transformers is imported.
    from src.models.gui_owl import load_bf16
    from src.profiling.inference import RequestTimer

    config = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    settings = config["inference"]
    if args.budget is not None:
        settings["max_visual_tokens"] = args.budget
    budget = settings["max_visual_tokens"]
    tasks = load_tasks(args.split)
    if args.task:
        tasks = [t for t in tasks if t.id == args.task]
        if not tasks:
            parser.error(f"No such task in {args.split}: {args.task}")
    config.update(
        dataset=DATASET, dataset_revision=REVISION, split=args.split, task=args.task,
        split_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        warmup=args.warmup, repeats=args.repeats, profile=args.profile,
        offline=args.offline, screenshots=len({t.screen_id for t in tasks}),
    )
    torch.set_num_threads(settings["cpu_threads"])
    if args.decode_mode != "eager":
        config["decode_mode"] = args.decode_mode
    if args.trace_decode:
        config["trace_decode"] = True
    if args.checkpoint:
        config["quantization"] = dict(group_size=args.group_size, scope=args.scope)
    if args.gemv_config:
        tiles = load_tiles(args.gemv_config, args.group_size)
        config["gemv"] = dict(tiles={k: vars(t) for k, t in tiles.items()})
    run = Run(args.results / "raw" / ("w4a16" if args.checkpoint else "bf16"), config)
    out = run.path.with_suffix("")
    out.mkdir(parents=True)
    print("Run:", run.path, flush=True)
    with run.phase("device") as metrics:
        check_gpu(metrics)
    with run.phase("load", cuda=True) as metrics:
        if args.checkpoint:
            from src.models.w4a16 import load_w4a16

            model, processor, generation = load_w4a16(config, args.offline, metrics, args.checkpoint)
            if args.gemv_config:
                for layer in model.modules():
                    if isinstance(layer, QuantLinear):
                        layer.gemv_config = tiles[f"{layer.out_features}x{layer.in_features}"]
        else:
            model, processor, generation = load_bf16(config, args.offline, metrics)
        timer = RequestTimer(model, processor, generation)
    if args.checkpoint:
        with run.phase("first_kernels", cuda=True) as metrics:
            metrics["shapes_out_in"] = warm_kernels(model)
    task = tasks[0]
    if args.decode_mode != "eager":
        from src.models.decode import prepare_decode

        with run.phase("decode_reference", cuda=True):
            ids, logits = decode_control(model, processor, generation, task, budget)
        with run.phase("decode_setup", cuda=True) as metrics:
            metrics.update(prepare_decode(model, args.decode_mode))
        with run.phase("decode_check", cuda=True) as metrics:
            new_ids, actual = decode_control(model, processor, generation, task, budget)
            torch.testing.assert_close(new_ids, ids, rtol=0, atol=0)
            torch.testing.assert_close(actual, logits, rtol=0, atol=0)
            steps = len(logits) - 1
            if steps < 1 or any(m.steps != steps for m in model.model.language_model.layers):
                raise RuntimeError("Decode did not cover all blocks and tokens")
            metrics.update(id=task.id, steps=steps, logits=logits.numel(), identical=True)
            del ids, logits, new_ids, actual
    with run.phase("warmup", cuda=True) as metrics:
        image = read_image(task)
        metrics["id"] = task.id
        for _ in range(args.warmup):
            metrics.update(timer.measure(image, task.instruction, budget))
        print(f"Warmup {task.id}:", metrics, flush=True)
    with run.phase("inference", cuda=True) as metrics:
        metrics["free_bytes_before"] = torch.cuda.mem_get_info()[0]
        passes = [measure_pass(timer, tasks, budget, out / f"pass-{n + 1}.jsonl")
                  for n in range(args.repeats)]
        metrics.update(aggregate(tasks, passes))
        print(metrics["quality"]["overall"], metrics["timing"]["action_ms"], flush=True)
    if args.profile or args.trace_decode:
        from src.profiling.trace import profile_cuda, profile_request

        with run.phase("profile", cuda=True) as metrics:
            path = args.results / "traces" / f"{out.name}.json.gz"
            profiler = profile_cuda if args.trace_decode else profile_request
            metrics.update(profiler(timer, image, task.instruction, budget, path))
            if metrics["response"] != passes[0][0].get("response"):
                raise RuntimeError("Profiled response differs from the measured response")
    run.data["status"] = "partial" if any(
        row["status"] == "oom" for rows in passes for row in rows
    ) else "ok"
    run.save()


if __name__ == "__main__":
    main()
