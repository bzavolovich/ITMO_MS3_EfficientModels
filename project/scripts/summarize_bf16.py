"""Recompute and check each pass before writing a compact CSV to stdout."""

import argparse
import csv
import json
import sys
from pathlib import Path

from src.evaluation.screenspot import load_tasks
from src.profiling.summary import MEASURES, aggregate


def read_benchmark(path):
    report = json.loads(path.read_bytes())
    if report["status"] not in ("ok", "partial"):
        raise ValueError(f"{path} has no finished benchmark")
    cfg = report["config"]
    tasks = load_tasks(cfg["split"])
    if cfg["task"]:
        tasks = [task for task in tasks if task.id == cfg["task"]]
    phases = {p["name"]: p for p in report["phases"]}
    passes = []
    for n in range(1, cfg["repeats"] + 1):
        predictions = path.with_suffix("") / f"pass-{n}.jsonl"
        passes.append([json.loads(s) for s in predictions.read_bytes().splitlines()])
    summary = aggregate(tasks, passes)
    if any(phases["inference"]["metrics"][k] != v for k, v in summary.items()):
        raise ValueError(f"{path} does not match per-request data")
    quality = summary["quality"]["overall"]
    row = {
        "run_id": path.stem, "split": cfg["split"], "task": cfg["task"],
        "budget": cfg["inference"]["max_visual_tokens"], "repeats": cfg["repeats"],
        "tasks": quality["total"], **quality["counts"], "hit_rate": quality["hit_rate"],
        "timed_actions": summary["timed_actions"], "changed_ids": len(summary["changed_ids"]),
    }
    for name in ("load", "inference"):
        for kind in ("allocated", "reserved"):
            row[f"{name}_peak_{kind}_bytes"] = phases[name][f"peak_{kind}_bytes"]
    for key in MEASURES:
        values = summary["timing"][key] or {}
        for stat in ("median", "p95"):
            row[f"{key}_{stat}"] = values.get(stat)
    return report, passes, row


def summary_row(path):
    return read_benchmark(path)[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    rows = [summary_row(path) for path in parser.parse_args().reports]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r["split"], r["task"] or "", r["budget"])))


if __name__ == "__main__":
    main()
