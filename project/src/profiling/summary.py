"""Aggregate repeated passes, retaining all tasks in the quality denominator."""

from collections import defaultdict
from statistics import median, quantiles

from src.evaluation.grounding import evaluate, summarize

MEASURES = ("visual_tokens", "prompt_tokens", "output_tokens", "prepare_ms", "vision_ms",
            "prefill_ms", "ttft_ms", "decode_ms", "decode_tps", "parse_ms", "action_ms")


def distribution(values):
    if not values:
        return None
    p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return {"median": median(values), "p95": p95, "min": min(values), "max": max(values)}


def aggregate(tasks, passes):
    quality, valid = [], []
    outputs = defaultdict(set)
    for rows in passes:
        scores = evaluate(tasks, rows)
        quality.append(summarize(scores))
        successful = {s["id"] for s in scores if s["status"] in ("hit", "miss")}
        for row in rows:
            outputs[row["id"]].add((row["status"], row.get("response")))
            if row["id"] in successful:
                valid.append(row)
    return {
        "quality": quality[0], "overall_by_pass": [q["overall"] for q in quality],
        "changed_ids": sorted(k for k, v in outputs.items() if len(v) > 1),
        "expected_requests": len(tasks) * len(passes), "timed_actions": len(valid),
        "timing": {key: distribution([row[key] for row in valid if row[key] is not None])
                   for key in MEASURES},
    }
