"""Pair GUI-Owl launch experiments by exact requests and check graph equivalence."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from scripts.compare_budgets import paired_delta
from scripts.summarize_bf16 import read_benchmark
from scripts.summarize_int4 import write_csv
from scripts.summarize_w4a16 import identity, paired_inputs
from src.evaluation.screenspot import DATASET, REVISION, ROOT, SPLITS, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.models.w4a16 import targets
from src.profiling.summary import distribution

WEIGHTS = ("BF16", "G128", "G64")


def read_series(paths, tiles, profile):
    runs = defaultdict(list)
    expected = None
    ids = set()
    for path in sorted(paths, key=lambda p: p.stem):
        run, passes, row = read_benchmark(path)
        cfg = run["config"].copy()
        phases = {p["name"]: p for p in run["phases"]}
        quant = cfg.pop("quantization", None)
        gemv = cfg.pop("gemv", None)
        mode = cfg.pop("decode_mode", "eager")
        group = quant["group_size"] if quant else None
        label = f"G{group}" if group else "BF16"
        if (run["status"] != "ok" or path.stem in ids or label not in WEIGHTS
                or cfg["dataset"] != DATASET or cfg["dataset_revision"] != REVISION
                or cfg["split_sha256"] != hashlib.sha256(SPLITS.read_bytes()).hexdigest()
                or cfg["prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
                or cfg["profile"] or cfg.get("trace_decode", False) != profile
                or bool(cfg["task"]) != profile or row["changed_ids"]
                or (quant and (group not in (64, 128) or quant["scope"] != "all"))
                or (gemv and not quant)
                or (gemv and gemv["tiles"] != tiles[str(group)])):
            raise ValueError(f"Incorrect comparison settings or responses in {path}")
        ids.add(path.stem)
        if quant and not gemv:
            if mode != "eager" or not profile:
                raise ValueError("GEMM is a diagnostic control only")
            mode = "gemm"
        load = phases["load"]["metrics"]
        if not load["tied_embeddings"] or load.get("replaced", []) != (targets("all") if group else []):
            raise ValueError("Wrong quantization scope")
        tasks = [t for t in load_tasks(cfg["split"]) if not profile or t.id == cfg["task"]]
        geometry, series = paired_inputs(tasks, passes)
        conditions = cfg, identity(run, phases), geometry
        if expected is not None and conditions != expected:
            raise ValueError("Different versions, device, model, settings or actual inputs")
        expected = conditions
        setup = phases.get("decode_setup")
        if mode in ("split", "graph"):
            check = phases["decode_check"]["metrics"]
            if (not check["identical"] or check["id"] != tasks[0].id
                    or check["steps"] != passes[0][0]["output_tokens"] - 1
                    or setup["metrics"] != dict(blocks=28, graphs=56 if mode == "graph" else 0)):
                raise ValueError("Incomplete logit or graph check")
        row["setup_ms"] = 1000 * setup["elapsed_s"] if setup else 0
        if profile:
            trace = phases["profile"]["metrics"]
            if trace["response"] != passes[0][0]["response"]:
                raise ValueError("Profiler changed the answer")
            record = json.loads((path.parents[2] / "steps.json").read_bytes())
            if record["run_id"] != path.stem or len(record["steps"]) != trace["output_tokens"] - 1:
                raise ValueError("Mismatched steps and run")
            row["steps"] = record["steps"]
        runs[label, mode].append((row, passes, series))
    keys = {(w, mode) for w in WEIGHTS for mode in ("eager", "graph")}
    if profile:
        keys.update((w, "split") for w in WEIGHTS)
        keys.update((w, "gemm") for w in WEIGHTS[1:])
    if set(runs) != keys or len({len(r) for r in runs.values()}) != 1:
        raise ValueError("Supply a complete, balanced series")
    for (label, mode), records in runs.items():
        for row, passes, _ in records:
            if mode == "gemm":
                continue
            base = runs[label, "eager"][0]
            for batch in passes:
                if [(r["response"], r["output_tokens"]) for r in batch] != [
                    (r["response"], r["output_tokens"]) for r in base[1][0]
                ]:
                    raise ValueError(f"Changed responses for {label} {mode}")
            if profile and [s["signature"] for s in row["steps"]] != [
                s["signature"] for s in base[0]["steps"]
            ]:
                raise ValueError(f"Changed GPU kernel sequence for {label} {mode}")
    return runs, tasks


def profile_rows(directory, tiles):
    runs, _ = read_series(directory.glob("*/raw/*/*.json"), tiles, True)
    rows = []
    for (weight, mode), records in runs.items():
        (r, _, _), = records
        steps = r["steps"]
        result = dict(weight=weight, mode=mode, run_id=r["run_id"], task=r["task"],
                      steps=len(steps), setup_ms=r["setup_ms"], decode_ms=r["decode_ms_median"],
                      decode_tps=r["decode_tps_median"], action_ms=r["action_ms_median"])
        for k in ("kernels", "launches", "graphs", "transfers", "stream_syncs", "projections"):
            value, = {s[k] for s in steps}
            result[k + "_per_step"] = value
        for k in ("busy", "gap", "overlap", "stream_sync", "projection", "gap_before_projection"):
            result[k + "_ms"] = sum(s[k + "_us"] for s in steps) / 1000
        result["gaps_ge_10us"] = sum(s["gaps_ge_10us"] for s in steps)
        rows.append(result)
    return sorted(rows, key=lambda row: (row["weight"], row["mode"]))


def comparison(directory, tiles):
    paths = [p for sub in ("bf16", "w4a16") for p in (directory / sub).glob("*.json")]
    runs, tasks = read_series(paths, tiles, False)
    screens = defaultdict(list)
    common = set(t.id for t in tasks)
    series = {}
    for task in tasks:
        screens[task.screen_id].append(task.id)
    for key, records in runs.items():
        series[key] = [p for _, _, observations in records for p in observations]
        for p in series[key]:
            common.intersection_update(i for i, (_, ms) in p.items() if ms is not None)
    if not common:
        raise ValueError("No common completed actions")
    # A different generated coordinate can change the number of decode steps.
    same_length = {t.id for i, t in enumerate(tasks) if t.id in common and len({
        passes[0][i]["output_tokens"] for records in runs.values() for _, passes, _ in records
    }) == 1}
    rows = {}
    for key, records in runs.items():
        weight, mode = key
        results = [r for r, _, _ in records]
        batches = [[r for batch in passes for r in batch if r["id"] in common] for _, passes, _ in records]
        row = dict(weight=weight, mode=mode, runs=len(records), repeats=results[0]["repeats"],
                   run_ids=" ".join(r["run_id"] for r in results), tasks=len(tasks),
                   hit=results[0]["hit"], invalid=results[0]["invalid"], paired_tasks=len(common),
                   setup_ms=median(r["setup_ms"] for r in results))
        for kind in ("allocated", "reserved"):
            row[f"peak_{kind}_bytes"] = max(r[f"inference_peak_{kind}_bytes"] for r in results)
        row["same_length_tasks"] = len(same_length)
        for k in ("output_tokens", "ttft_ms", "prefill_ms", "decode_ms", "decode_tps", "action_ms"):
            stats = distribution([r[k] for batch in batches for r in batch])
            row[k] = stats["median"]
            row[k + "_p95"] = stats["p95"]
            if k in ("decode_tps", "action_ms"):
                row[k + "_by_run"] = " ".join(f"{median(r[k] for r in b):.3f}" for b in batches)
                row[k + "_same_length"] = (median(r[k] for batch in batches for r in batch
                                                  if r["id"] in same_length) if same_length else None)
        rows[key] = row
    pairs = []
    comparisons = [((w, "eager"), (w, "graph")) for w in WEIGHTS]
    comparisons += [(("BF16", mode), (w, "graph")) for mode in ("graph", "eager") for w in WEIGHTS[1:]]
    for a, b in comparisons:
        change = paired_delta(list(screens.values()), series[a], series[b], timed_ids=common)
        pairs.append(dict(reference="_".join(a), variant="_".join(b),
                          decode_speedup=rows[b]["decode_tps"] / rows[a]["decode_tps"],
                          action_speedup=rows[a]["action_ms"] / rows[b]["action_ms"], **change))
    return [rows[w, m] for m in ("eager", "graph") for w in WEIGHTS], pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tiles", type=Path, default=ROOT / "configs/gemv_3070ti.json")
    parser.add_argument("--profiles", action="store_true")
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    tiles = json.loads(args.tiles.read_bytes())
    if args.profiles:
        rows = profile_rows(args.directory, tiles)
    else:
        rows, pairs = comparison(args.directory, tiles)
        if args.pairs:
            with args.pairs.open("w", newline="") as f:
                write_csv(f, pairs)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
