"""Compare MLP-only and full W4A16 on the same ScreenSpot-V2 dev inputs."""

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from scripts.compare_budgets import paired_delta
from scripts.summarize_bf16 import read_benchmark
from scripts.summarize_int4 import write_csv
from scripts.summarize_w4a16 import GROUPS, identity, paired_inputs, validation_rows
from src.evaluation.screenspot import DATASET, REVISION, SPLITS, load_tasks
from src.models.grounding import SYSTEM_PROMPT
from src.models.w4a16 import targets


def quality_run(path, tasks, scope):
    report, passes, stats = read_benchmark(path)
    cfg = report["config"].copy()
    # Quality always uses pass one, even when a timing run included more passes.
    cfg.pop("repeats")
    quant = cfg.pop("quantization", {})
    group = quant.get("group_size")
    if (quant.get("scope") != scope or (scope and group not in GROUPS)
            or cfg["split"] != "dev" or cfg["task"] or cfg["profile"]
            or cfg.get("gemv") or cfg.get("decode_mode", "eager") != "eager"
            or cfg["dataset"] != DATASET or cfg["dataset_revision"] != REVISION
            or cfg["split_sha256"] != hashlib.sha256(SPLITS.read_bytes()).hexdigest()
            or cfg["prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()):
        raise ValueError(f"Unexpected scope, inputs or decode mode in {path}")
    phases = {p["name"]: p for p in report["phases"]}
    load = phases["load"]["metrics"]
    names = targets(scope) if scope else []
    if load.get("replaced", []) != names or not load["tied_embeddings"]:
        raise ValueError(f"Unexpected projections or embeddings in {path}")
    geometry, series = paired_inputs(tasks, passes)
    label = f"{scope.upper()}_G{group}" if scope else "BF16"
    row = dict(variant=label, run_id=path.stem, int4_layers=len(names),
               weight_bytes=load["weight_bytes"])
    for field in ("split", "budget", "tasks", "hit", "miss", "invalid", "missing",
                  "oom", "truncated", "error", "hit_rate", "inference_peak_allocated_bytes"):
        row[field] = stats[field]
    quality = phases["inference"]["metrics"]["quality"]
    for field in ("by_data_type", "by_size", "by_platform"):
        for category, result in quality[field].items():
            row[f"{category}_hit"] = result["counts"]["hit"]
            row[f"{category}_total"] = result["total"]
    return group, row, series[0], (cfg, identity(report, phases), geometry)


def compare_quality(baseline, mlp, samples=10000):
    tasks = load_tasks("dev")
    screens = defaultdict(list)
    for task in tasks:
        screens[task.screen_id].append(task.id)
    checks = validation_rows((mlp / "validation").glob("*.json"), scopes=("mlp",))
    verified = {r["group_size"]: r["weight_bytes"] for r in checks if r["reload_verified"]}
    rows, hits = {}, {}
    expected = None
    for scope, folder in ((None, baseline / "bf16"), ("all", baseline / "w4a16"),
                          ("mlp", mlp / "w4a16")):
        for path in sorted(folder.glob("*.json")):
            group, row, scores, conditions = quality_run(path, tasks, scope)
            if scope == "mlp" and verified.get(group) != row["weight_bytes"]:
                raise ValueError(f"Missing or inconsistent MLP checkpoint control for {path}")
            if expected is not None and expected != conditions:
                raise ValueError("Different configuration, environment or actual inputs")
            expected = conditions
            key = (scope, group)
            if key in rows:
                raise ValueError(f"Duplicate run for {key}")
            rows[key], hits[key] = row, scores
    base = (None, None)
    order = [base] + [(s, g) for g in GROUPS for s in ("all", "mlp")]
    if set(rows) != set(order):
        raise ValueError("Expected BF16, full and MLP-only W4A16 for both group sizes")
    pairs = []
    comparisons = [(a, ("mlp", g)) for g in GROUPS for a in (base, ("all", g))]
    comparisons.append((("mlp", 128), ("mlp", 64)))
    for a, b in comparisons:
        x, y = hits[a], hits[b]
        delta = paired_delta(list(screens.values()), [x], [y], samples=samples, quality_only=True)
        pairs.append(dict(reference=rows[a]["variant"], variant=rows[b]["variant"],
                          lost=sum(x[i][0] > y[i][0] for i in x),
                          gained=sum(x[i][0] < y[i][0] for i in x), **delta))
    return [rows[key] for key in order], pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Stage 5 directory with bf16 and w4a16")
    parser.add_argument("mlp", type=Path, help="MLP-only directory with validation and w4a16")
    parser.add_argument("--pairs", type=Path, help="Write paired hit-rate differences and intervals")
    args = parser.parse_args()
    rows, pairs = compare_quality(args.baseline, args.mlp)
    if args.pairs:
        with args.pairs.open("w") as file:
            write_csv(file, pairs)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
