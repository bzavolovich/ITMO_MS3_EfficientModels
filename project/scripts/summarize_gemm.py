"""Recompute GEMM latency, speedup and numerical checks from paired GPU runs."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.benchmark_gemm import SHAPES, TOLERANCE, VARIANTS, row_counts
from scripts.summarize_int4 import write_csv
from src.profiling.summary import distribution


def logical_bytes(m, n, k, group, variant):
    """One read of the layer inputs and one write of its output, excluding scratch."""
    weights = 2 * n * k if variant.endswith("_bf16") else n * (
        (k + 1) // 2 + 2 * ((k + group - 1) // group)
    )
    return 2 * m * (k + n) + weights


def error_stats(records):
    count = sum(r["count"] for r in records)
    worst = max(records, key=lambda r: r["max_abs"])
    if any(not 0 <= r["max_tolerance_ratio"] <= 1 or not 0 <= r["different"] <= r["count"]
           or any(not math.isfinite(r[k]) or r[k] < 0 for k in ("abs_sum", "sq_sum", "max_abs"))
           for r in records):
        raise ValueError("Invalid errors or tolerance exceeded")
    return dict(count=count, different=sum(r["different"] for r in records),
                mae=math.fsum(r["abs_sum"] for r in records) / count,
                mse=math.fsum(r["sq_sum"] for r in records) / count, max_abs=worst["max_abs"],
                max_tolerance_ratio=max(r["max_tolerance_ratio"] for r in records))


def checked_run(report):
    phases = {p["name"]: p["metrics"] for p in report["phases"]}
    if report["status"] != "ok" or any(p["status"] != "ok" for p in report["phases"]):
        raise ValueError("Incomplete GEMM run")
    cfg = report["config"].copy()
    group = cfg.pop("group_size")
    if group not in (128, 64) or cfg["tolerance"] != TOLERANCE:
        raise ValueError("Unexpected group or tolerance")
    device, load, capture = (phases[name] for name in ("device", "load", "capture"))
    prompt, decode = capture["prompt_tokens"], len(capture["generated_ids"]) - 1
    layers = phases["verify"]["layers"]
    shapes = Counter(f"{n}x{k}" for n, k in (r["shape"] for r in layers.values()))
    if (len(layers) != 196 or shapes != load["shapes_out_in"] or decode < 1
            or set(shapes) != {f"{n}x{k}" for n, k in SHAPES.values()}):
        raise ValueError("Incomplete layer coverage")
    for stage, m in (("prefill", prompt), ("decode", decode)):
        if any(r[stage]["count"] != m * r["shape"][0] for r in layers.values()):
            raise ValueError(f"Incorrect {stage} output count")

    cases, fingerprints = {}, {}
    for projection, (n, k) in SHAPES.items():
        phase = phases[projection]
        fingerprints[projection] = phase["inputs_sha256"]
        if [r["m"] for r in phase["cases"]] != row_counts(prompt):
            raise ValueError(f"Incomplete M grid for {projection}")
        for case in phase["cases"]:
            m = case["m"]
            if set(case["timings"]) != set(VARIANTS) or case["quantization"]["count"] != m * n:
                raise ValueError("Missing variant or invalid output size")
            for timing in case["timings"].values():
                samples = timing["samples_us"]
                if (timing["error"]["count"] != m * n or len(samples) != cfg["repeats"]
                        or not all(math.isfinite(t) and t > 0 for t in samples)):
                    raise ValueError("Invalid samples or implementation error count")
            cases[projection, m] = case
    identity = (cfg, report["environment"], device["gpu"], device["compute_capability"],
                device["driver"], load, capture, fingerprints,
                {key: case["tile"] for key, case in cases.items()},
                {key: r["shape"] for key, r in layers.items()})
    return identity, group, cases, layers


def summarize_cases(base, cases, projection, m, variants=VARIANTS):
    n, k = SHAPES[projection]
    refs = [median(c["timings"]["torch_bf16"]["samples_us"]) for c in cases]
    baseline = median(t for c in cases for t in c["timings"]["torch_bf16"]["samples_us"])
    quant = cases[0]["quantization"]
    for name in variants:
        timings = [c["timings"][name] for c in cases]
        samples = [t for r in timings for t in r["samples_us"]]
        stats = distribution(samples)
        ratios = [ref / median(r["samples_us"]) for ref, r in zip(refs, timings)]
        size = logical_bytes(m, n, k, base["group_size"], name)
        yield dict(
            **base, projection=projection, m=m, n=n, k=k, variant=name, samples=len(samples),
            median_us=stats["median"], p95_us=stats["p95"], speedup=baseline / stats["median"],
            min_run_speedup=min(ratios), max_run_speedup=max(ratios),
            faster_runs=sum(r > 1 for r in ratios), logical_bytes=size,
            effective_gbs=size / stats["median"] / 1000,
            **error_stats([timings[0]["error"]]),
            quant_mae=quant["abs_sum"] / quant["count"], quant_mse=quant["sq_sum"] / quant["count"],
            max_first_ms=max(r["first_ms"] for r in timings),
            extra_allocated_bytes=max(r["peak_allocated_bytes"] - r["initial_allocated_bytes"]
                                      for r in timings),
            peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in timings),
            peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in timings),
        )


def summarize(paths, fp32_reduction=False):
    groups = {128: [], 64: []}
    identity = None
    for path in sorted(paths):
        report = json.loads(path.read_bytes())
        if report["config"]["allow_bf16_reduced_precision_reduction"] == fp32_reduction:
            continue
        current, group, cases, layers = checked_run(report)
        if identity is not None and identity != current:
            raise ValueError("Incompatible model, inputs, hardware or benchmark settings")
        identity = current
        groups[group].append((path.stem, cases, layers))
    if not groups[128] or len(groups[128]) != len(groups[64]):
        raise ValueError("Supply the same positive number of runs for G=128 and G=64")
    rows, validation = [], []
    for group, runs in groups.items():
        ids, cases, layers = zip(*runs)
        if len(set(ids)) != len(ids) or any(layer != layers[0] for layer in layers):
            raise ValueError("Duplicate run or inconsistent verification across repeats")
        cfg = identity[0]
        base = dict(group_size=group, task=cfg["task"], block=cfg["block"], runs=len(runs),
                    fp32_reduction=fp32_reduction, run_ids=" ".join(ids))
        for key in cases[0]:
            same_shape = [run[key] for run in cases]
            if any(c["quantization"] != same_shape[0]["quantization"]
                   or any(c["timings"][v]["error"] != same_shape[0]["timings"][v]["error"]
                          for v in VARIANTS) for c in same_shape[1:]):
                raise ValueError(f"Numerical results changed between runs for {key}")
            rows.extend(summarize_cases(base, same_shape, *key))
        for stage in ("prefill", "decode"):
            records = [r[stage] for r in layers[0].values()]
            worst = max(layers[0], key=lambda name: layers[0][name][stage]["max_abs"])
            pair = layers[0][worst][stage]["worst_pair"]
            validation.append(dict(group_size=group, task=cfg["task"], stage=stage,
                                   layers=len(records), **error_stats(records), worst_layer=worst,
                                   actual=pair[0], reference=pair[1]))
    return rows, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--fp32-reduction", action="store_true", help="Select the FP32 control runs")
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    rows, validation = summarize(args.reports, args.fp32_reduction)
    if args.validation:
        with args.validation.open("w", newline="") as file:
            write_csv(file, validation)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
