"""Check the frozen ScreenSpot-V2 test runs and compare the three models in pairs."""

import argparse
import hashlib
import json
import math
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from scripts.summarize_bf16 import read_benchmark
from scripts.summarize_int4 import write_csv
from scripts.summarize_w4a16 import identity
from src.evaluation.grounding import evaluate
from src.evaluation.screenspot import DATASET, REVISION, ROOT, SPLITS, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.models.w4a16 import targets
from src.profiling.summary import MEASURES, aggregate, distribution

VARIANTS = {"BF16": (None, None), "ALL_G128": ("all", 128), "MLP_G64": ("mlp", 64)}


@dataclass
class Trial:
    stats: dict
    records: list
    phases: dict
    scores: list


def expected_config(tasks):
    cfg = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    cfg.update(dataset=DATASET, dataset_revision=REVISION, split="test", task=None,
               split_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
               prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
               warmup=3, repeats=1, profile=False, offline=True, decode_mode="graph",
               screenshots=len({t.screen_id for t in tasks}))
    return cfg


def check_variant(config, expected, tiles, load):
    cfg = config.copy()
    quant = cfg.pop("quantization", None)
    gemv = cfg.pop("gemv", None)
    for name, (scope, group) in VARIANTS.items():
        wanted = dict(scope=scope, group_size=group) if scope else None
        if quant != wanted:
            continue
        settings = dict(tiles=tiles[str(group)]) if scope else None
        if cfg != expected or gemv != settings:
            raise ValueError(f"Incorrect test configuration or GEMV settings for {name}")
        if not load["tied_embeddings"] or load.get("replaced", []) != (targets(scope) if scope else []):
            raise ValueError(f"Wrong decoder projections or embeddings for {name}")
        return name
    raise ValueError(f"Unexpected quantization on test: {quant}")


def check_inputs(tasks, records, geometry):
    if [r["id"] for r in records] != [t.id for t in tasks]:
        raise ValueError("Expected all test tasks in the same order")
    for task, record in zip(tasks, records, strict=True):
        if record["status"] == "oom":
            continue
        fields = tuple(record[k] for k in ("input_wh", "resized_wh", "visual_tokens", "prompt_tokens"))
        if (fields[0] != [task.width, task.height] or geometry.setdefault(task.id, fields) != fields
                or not 0 < fields[2] <= 1024):
            raise ValueError(f"Different resolution or prompt for {task.id}")
        steps = record["output_tokens"] - 1
        if steps > 0 and (record["decode_ms"] <= 0 or not math.isclose(
                record["decode_tps"], steps * 1000 / record["decode_ms"])):
            raise ValueError(f"Inconsistent decode rate for {task.id}")


def read_trials(directory, tasks):
    runs = {name: [] for name in VARIANTS}
    expected = expected_config(tasks)
    tiles = json.loads((ROOT / "configs/gemv_3070ti.json").read_bytes())
    geometry = {}
    platform = None
    previous = None
    for number, order in enumerate((list(VARIANTS), list(reversed(VARIANTS))), start=1):
        folder = directory / f"pass-{number}" / "raw"
        labels = []
        for path in sorted(folder.glob("*/*.json"), key=lambda p: p.stem):
            report, passes, stats = read_benchmark(path)
            phases = {p["name"]: p for p in report["phases"]}
            name = check_variant(report["config"], expected, tiles, phases["load"]["metrics"])
            current = identity(report, phases)
            if platform is not None and current != platform:
                raise ValueError("Different device, software, attention or generation")
            platform = current
            if previous is not None and report["started_utc"] <= previous:
                raise ValueError("Duplicate or out-of-order runs")
            previous = report["started_utc"]
            records, = passes
            check_inputs(tasks, records, geometry)
            check = phases["decode_check"]["metrics"]
            if (phases["decode_setup"]["metrics"] != dict(blocks=28, graphs=56)
                    or not check["identical"] or check["id"] != tasks[0].id
                    or check["steps"] != records[0]["output_tokens"] - 1):
                raise ValueError(f"Missing CUDA Graph control in {path}")
            runs[name].append(Trial(stats, records, phases, evaluate(tasks, records)))
            labels.append(name)
        if labels != order:
            raise ValueError(f"Expected pass {number} in order {order}, got {labels}")
    return runs


def timing_sets(runs):
    """All six observations must have a parsed point and at least one decode step."""
    common, same = [], []
    trials = [trial for pair in runs.values() for trial in pair]
    for i in range(len(trials[0].records)):
        if all(t.scores[i]["status"] in ("hit", "miss") and t.records[i]["decode_tps"] is not None
               for t in trials):
            common.append(i)
            if len({t.records[i]["output_tokens"] for t in trials}) == 1:
                same.append(i)
    if not common:
        raise ValueError("No common completed requests")
    return common, same


def summary(name, trials, tasks, common, same):
    result = aggregate(tasks, [t.records for t in trials])
    overall = result["quality"]["overall"]
    load = trials[0].phases["load"]["metrics"]
    if load != trials[1].phases["load"]["metrics"]:
        raise ValueError(f"Model changed between passes for {name}")
    row = dict(variant=name, run_ids=" ".join(t.stats["run_id"] for t in trials),
               tasks=len(tasks), screens=len({t.screen_id for t in tasks}),
               **overall["counts"], hit_rate=overall["hit_rate"],
               second_pass_hit=result["overall_by_pass"][1]["counts"]["hit"],
               changed_responses=len(result["changed_ids"]), timed_actions=result["timed_actions"],
               paired_tasks=len(common), same_length_tasks=len(same),
               int4_layers=len(load.get("replaced", [])), weight_bytes=load["weight_bytes"],
               packed_bytes=load.get("packed_bytes", 0), scale_bytes=load.get("scale_bytes", 0))
    for stage in ("load", "inference"):
        for kind in ("allocated", "reserved"):
            key = f"{stage}_peak_{kind}_bytes"
            row[key] = max(t.stats[key] for t in trials)
    row["graph_setup_ms"] = median(1000 * t.phases["decode_setup"]["elapsed_s"] for t in trials)
    for key in MEASURES:
        values = [t.records[i][key] for t in trials for i in common]
        stats = distribution(values)
        row[key] = stats["median"]
        row[key + "_p95"] = stats["p95"]
    for key in ("decode_tps", "action_ms"):
        row[key + "_all_valid"] = result["timing"][key]["median"]
        row[key + "_same_length"] = (median(t.records[i][key] for t in trials for i in same)
                                      if same else None)
        for n, trial in enumerate(trials, start=1):
            per_run = distribution([trial.records[i][key] for i in common])
            row[f"{key}_pass{n}"] = per_run["median"]
            if key == "action_ms":
                row[f"{key}_p95_pass{n}"] = per_run["p95"]
    for field in ("by_data_type", "by_size", "by_platform"):
        for category, metrics in result["quality"][field].items():
            row[f"{category}_hit"] = metrics["counts"]["hit"]
            row[f"{category}_total"] = metrics["total"]
    return row


def paired_results(tasks, runs, common, samples=10000):
    """Draw screenshots once per sample and reuse their tasks for all models and both passes."""
    groups = defaultdict(list)
    for i, t in enumerate(tasks):
        groups[t.screen_id].append(i)
    screens = list(groups.values())
    names = list(runs)
    hits = np.array([[s["status"] == "hit" for s in runs[name][0].scores] for name in names],
                    dtype=np.int64)
    # Keep the timing pass dimension separate until after resampling by task.
    values = np.array([[[[t.records[i][key] for i in common] for t in runs[name]]
                        for name in names] for key in ("action_ms", "decode_tps")])
    timing_index = np.full(len(tasks), -1, dtype=int)
    timing_index[common] = np.arange(len(common))
    pairs = list(combinations(range(len(names)), 2))

    def differences(ids):
        counts = hits[:, ids].sum(axis=1)
        timed = timing_index[ids]
        timed = timed[timed >= 0]
        if len(timed):
            ms, tps = np.median(values[..., timed], axis=(2, 3))
        else:
            ms = tps = np.full(len(names), np.nan)
        return [[(counts[b] - counts[a]) * 100 / len(ids), ms[b] - ms[a], ms[a] / ms[b],
                 tps[b] - tps[a], tps[b] / tps[a]] for a, b in pairs]

    rng = Random(2026)
    point = differences(np.arange(len(tasks)))
    draws = np.empty((samples, len(pairs), 5))
    for n in range(samples):
        draw = rng.choices(screens, k=len(screens))
        draws[n] = differences(np.array([i for group in draw for i in group]))
    low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
    rows = []
    for j, (a, b) in enumerate(pairs):
        row = dict(reference=names[a], variant=names[b],
                   lost=int((hits[a] > hits[b]).sum()), gained=int((hits[a] < hits[b]).sum()))
        for k, key in enumerate(("hit_pp", "action_ms", "action_speedup", "decode_tps", "decode_speedup")):
            row[key], row[key + "_low"], row[key + "_high"] = point[j][k], low[j, k], high[j, k]
        rows.append(row)
    return rows


def compare(directory, samples=10000):
    tasks = load_tasks("test")
    runs = read_trials(directory, tasks)
    common, same = timing_sets(runs)
    rows = [summary(name, trials, tasks, common, same) for name, trials in runs.items()]
    base = rows[0]
    for row in rows:
        if row["weight_bytes"] != base["weight_bytes"] - 3 * row["packed_bytes"] + row["scale_bytes"]:
            raise ValueError("Inconsistent BF16 and packed storage")
        row["peak_saved_pct"] = 100 * (1 - row["inference_peak_allocated_bytes"] /
                                      base["inference_peak_allocated_bytes"])
        row["action_speedup"] = base["action_ms"] / row["action_ms"]
        row["decode_speedup"] = row["decode_tps"] / base["decode_tps"]
    return rows, paired_results(tasks, runs, common, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with pass-1 and pass-2 from benchmark_final.sh")
    parser.add_argument("--output", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()
    rows, pairs = compare(args.directory)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("final", rows), ("final_pairs", pairs)):
        with (args.output / f"{name}.csv").open("w", newline="") as file:
            write_csv(file, data)


if __name__ == "__main__":
    main()
