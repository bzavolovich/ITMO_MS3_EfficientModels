"""Paired bootstrap of resolution effects on the frozen smoke screenshots."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median, quantiles

from src.evaluation.grounding import evaluate
from src.evaluation.screenspot import load_tasks


def read_series(path, tasks):
    run = json.loads(path.read_bytes())
    cfg = run["config"]
    if cfg["split"] != "smoke" or cfg["task"] is not None:
        return None
    if run["status"] != "ok":
        raise ValueError(f"Expected a completed smoke series in {path}")
    passes = []
    for i in range(1, cfg["repeats"] + 1):
        file = path.with_suffix("") / f"pass-{i}.jsonl"
        rows = [json.loads(line) for line in file.read_bytes().splitlines()]
        scores = evaluate(tasks, rows)
        if any(s["status"] not in ("hit", "miss") for s in scores):
            raise ValueError("Paired latency comparison requires full coverage")
        by_id = {r["id"]: r for r in rows}
        passes.append({s["id"]: (int(s["status"] == "hit"), by_id[s["id"]]["action_ms"])
                       for s in scores})
    budget = cfg["inference"].pop("max_visual_tokens")
    return budget, passes, cfg


def paired_delta(groups, reference, variant, samples=10000, timed_ids=None, *, quality_only=False):
    def delta(draw):
        ids = [task for group in draw for task in group]
        hit = sum(variant[0][i][0] - reference[0][i][0] for i in ids) * 100 / len(ids)
        if quality_only:
            return (hit,)
        if timed_ids is not None:
            ids = [i for i in ids if i in timed_ids]
            if not ids:
                return hit, None
        times = [median(p[i][1] for p in series for i in ids) for series in (reference, variant)]
        return hit, times[1] - times[0]

    rng = Random(2026)
    draws = [delta(rng.choices(groups, k=len(groups))) for _ in range(samples)]
    out = {}
    names = ("hit_pp",) if quality_only else ("hit_pp", "action_ms")
    for name, point, values in zip(names, delta(groups), zip(*draws), strict=True):
        cuts = quantiles([x for x in values if x is not None], n=40, method="inclusive")
        out.update({name: point, f"{name}_low": cuts[0], f"{name}_high": cuts[-1]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    tasks = load_tasks("smoke")
    groups = defaultdict(list)
    for t in tasks:
        groups[t.screen_id].append(t.id)
    series = {}
    settings = None
    for path in parser.parse_args().reports:
        data = read_series(path, tasks)
        if data is None:
            continue
        budget, passes, cfg = data
        if budget in series or (settings is not None and settings != cfg):
            parser.error("Select one comparable smoke series per budget")
        series[budget], settings = passes, cfg
    if 1024 not in series:
        parser.error("Provide a reference series with a budget of 1024")
    rows = [{"budget": k, **paired_delta(list(groups.values()), series[1024], v)}
            for k, v in sorted(series.items()) if k != 1024]
    if not rows:
        parser.error("Provide a second budget for comparison")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
