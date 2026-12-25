"""Recompute the paired GUI-Owl 2B comparison and integration checks from raw runs."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from scripts.compare_budgets import paired_delta
from scripts.summarize_bf16 import read_benchmark
from scripts.summarize_int4 import write_csv
from src.evaluation.grounding import evaluate
from src.evaluation.screenspot import DATASET, REVISION, SPLITS, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.models.w4a16 import SCOPES, targets
from src.profiling.summary import MEASURES, distribution

GROUPS = (128, 64)


def identity(report, phases):
    gpu = phases["device"]["metrics"]
    load = phases["load"]["metrics"]
    fields = ("shapes_out_in", "tied_embeddings", "processor", "image_processor",
              "attention_text", "attention_vision", "generation")
    return (report["environment"], gpu["gpu"], gpu["driver"], gpu["compute_capability"],
            {k: load[k] for k in fields})


def paired_inputs(tasks, passes):
    """Keep invalid answers in quality, exclude them from the common timing set."""
    geometry, series = {}, []
    for rows in passes:
        if [r["id"] for r in rows] != [t.id for t in tasks]:
            raise ValueError("Different tasks or task order")
        stats = {}
        for row, score in zip(rows, evaluate(tasks, rows), strict=True):
            key = row["id"]
            if row["status"] == "oom":
                raise ValueError("Cannot verify input geometry for an OOM request")
            size = tuple(row[k] for k in ("input_wh", "resized_wh", "visual_tokens", "prompt_tokens"))
            if geometry.setdefault(key, size) != size:
                raise ValueError(f"Input changed across passes for {key}")
            valid = score["status"] in ("hit", "miss")
            stats[key] = (int(score["status"] == "hit"), row["action_ms"] if valid else None)
        series.append(stats)
    return geometry, series


def compare_runs(paths, samples=10000, gemv_tiles=None):
    baseline = (None, False)
    order = [baseline] + [(g, False) for g in GROUPS]
    if gemv_tiles is not None:
        order.extend((g, True) for g in GROUPS)
    runs = {}
    expected = None
    for path in paths:
        report, passes, row = read_benchmark(path)
        cfg = report["config"].copy()
        quant = cfg.pop("quantization", None)
        group = quant["group_size"] if quant else None
        gemv = cfg.pop("gemv", None)
        key = (group, gemv is not None)
        if (key not in order or key in runs or (quant and (quant["scope"] != "all" or group not in GROUPS))
                or (gemv is not None and gemv["tiles"] != gemv_tiles[str(group)])
                or cfg["task"] or cfg["profile"] or cfg["dataset"] != DATASET
                or cfg["dataset_revision"] != REVISION
                or cfg["split_sha256"] != hashlib.sha256(SPLITS.read_bytes()).hexdigest()
                or cfg["prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()):
            raise ValueError(f"Unexpected comparison run {path}")
        phases = {p["name"]: p for p in report["phases"]}
        load = phases["load"]["metrics"]
        if not load["tied_embeddings"] or load.get("replaced", []) != (targets("all") if group else []):
            raise ValueError(f"Unexpected projections or embeddings in {path}")
        tasks = load_tasks(cfg["split"])
        geometry, series = paired_inputs(tasks, passes)
        conditions = (cfg, identity(report, phases), geometry)
        if expected is not None and conditions != expected:
            raise ValueError("Mismatched model, generation, device, versions or actual inputs")
        expected = conditions
        label = f"G{group}" if group else "BF16"
        if group and gemv_tiles is not None:
            label += "_GEMV" if gemv else "_GEMM"
        row = dict(variant=label, weight_bytes=load["weight_bytes"],
                   projection_bytes=load["projection_bytes"], **row)
        runs[key] = (row, series, passes)
    if set(runs) != set(order):
        raise ValueError("Provide BF16 and both groups exactly once for each decode kernel")
    screens = defaultdict(list)
    for task in tasks:
        screens[task.screen_id].append(task.id)
    timed = set(geometry)
    for _, series, _ in runs.values():
        for observations in series:
            timed.intersection_update(i for i, (_, ms) in observations.items() if ms is not None)
    if not timed:
        raise ValueError("No common completed actions")
    base, ref, _ = runs[baseline]
    pairs = []
    for group, use_gemv in order:
        row, series, passes = runs[group, use_gemv]
        if group:
            packed = base["projection_bytes"] // 4 + base["projection_bytes"] // group
            if (row["projection_bytes"] != packed or row["weight_bytes"] !=
                    base["weight_bytes"] - base["projection_bytes"] + packed):
                raise ValueError("Inconsistent INT4 storage")
        common = [r for rows in passes for r in rows if r["id"] in timed]
        row["paired_tasks"] = len(timed)
        for measure in MEASURES:
            stats = distribution([r[measure] for r in common if r[measure] is not None])
            for stat in ("median", "p95"):
                row[f"paired_{measure}_{stat}"] = stats[stat]
        row.update(speedup=base["paired_action_ms_median"] / row["paired_action_ms_median"],
                   decode_speedup=row["paired_decode_tps_median"] / base["paired_decode_tps_median"],
                   peak_saved_pct=100 * (1 - row["inference_peak_allocated_bytes"] /
                                         base["inference_peak_allocated_bytes"]),
                   lost=sum(ref[0][i][0] > series[0][i][0] for i in ref[0]),
                   gained=sum(ref[0][i][0] < series[0][i][0] for i in ref[0]))
    comparisons = [(baseline, key) for key in order[1:]]
    if gemv_tiles is None:
        comparisons.append(((128, False), (64, False)))
    else:
        comparisons.extend(((g, False), (g, True)) for g in GROUPS)
    for a, b in comparisons:
        delta = paired_delta(list(screens.values()), runs[a][1], runs[b][1],
                             samples=samples, timed_ids=timed)
        if gemv_tiles is not None:
            before, after = runs[a][0], runs[b][0]
            delta.update(action_speedup=before["paired_action_ms_median"] / after["paired_action_ms_median"],
                         decode_speedup=after["paired_decode_tps_median"] / before["paired_decode_tps_median"],
                         changed_responses=sum(x["response"] != y["response"]
                                               for x, y in zip(runs[a][2][0], runs[b][2][0], strict=True)))
        pairs.append(dict(reference=runs[a][0]["variant"], variant=runs[b][0]["variant"], **delta))
    return [runs[key][0] for key in order], pairs


def validation_rows(paths, scopes=SCOPES):
    rows = {}
    expected = None
    for path in paths:
        run = json.loads(path.read_bytes())
        cfg = run["config"].copy()
        quant = cfg.pop("quantization")
        group, scope = quant["group_size"], quant["scope"]
        reload = cfg.pop("reload")
        phases = {p["name"]: p for p in run["phases"]}
        if run["status"] != "ok" or (group, scope) in rows:
            raise ValueError(f"Failed or duplicate validation {path}")
        key = (cfg, identity(run, phases), phases["baseline"]["metrics"])
        if expected is not None and key != expected:
            raise ValueError("Different validation conditions")
        expected = key
        q = phases["quantize"]
        m = q["metrics"]
        ref = phases["reference"]["metrics"]
        if (m["replaced"] != targets(scope) or not m["tied_embeddings"]
                or any(not 0 <= ref[p]["max_tolerance_ratio"] <= 1 for p in ("prefill", "decode"))):
            raise ValueError(f"Incorrect replacements or numerical check in {path}")
        if scope == "all" and not reload:
            raise ValueError("Missing checkpoint control")
        if reload:
            save, control = phases["save"]["metrics"], phases["control"]["metrics"]
            if (not control["identical"] or save["ids"] != control["ids"]
                    or phases["reload"]["metrics"]["weight_bytes"] != m["weight_bytes"]):
                raise ValueError("Checkpoint mismatch")
        row = dict(run_id=path.stem, task=cfg["task"], group_size=group, scope=scope,
                   replaced=len(m["replaced"]), weight_bytes=m["weight_bytes"],
                   packed_bytes=m["packed_bytes"], scale_bytes=m["scale_bytes"],
                   allocated_after_bytes=m["allocated_after_bytes"],
                   quantize_peak_allocated_bytes=q["peak_allocated_bytes"],
                   quantize_peak_reserved_bytes=q["peak_reserved_bytes"], reload_verified=reload)
        for name, errors in (("fused_ref", ref["triton_vs_reference"]),
                             ("ref_bf16", ref["reference_vs_bf16"]),
                             ("fused_bf16", phases["triton"]["metrics"]["vs_bf16"])):
            for k, err in errors.items():
                row[f"{name}_{k}_mae"] = err["mae"]
        rows[group, scope] = row
    keys = [(g, s) for g in GROUPS for s in scopes]
    if set(rows) != set(keys):
        raise ValueError(f"Expected validation scopes {scopes} per group")
    return [rows[key] for key in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing bf16, w4a16 and validation")
    parser.add_argument("--validation", type=Path, help="Write the ten numerical controls as CSV")
    parser.add_argument("--pairs", type=Path, help="Write paired bootstrap intervals")
    parser.add_argument("--gemv-config", type=Path, help="Compare BF16, GEMM and tuned GEMV together")
    args = parser.parse_args()
    if args.validation:
        checks = validation_rows((args.runs / "validation").glob("*.json"))
        with args.validation.open("w") as file:
            write_csv(file, checks)
    paths = [p for mode in ("bf16", "w4a16") for p in (args.runs / mode).glob("*.json")]
    tiles = json.loads(args.gemv_config.read_text()) if args.gemv_config else None
    rows, pairs = compare_runs(paths, gemv_tiles=tiles)
    if args.pairs:
        with args.pairs.open("w") as file:
            write_csv(file, pairs)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
