"""Analyze the paired PyTorch traces locally with Perfetto Trace Processor."""

import argparse
import csv
import io
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.screenspot import ROOT
from src.profiling.timeline import timeline

SQL = ROOT / "src/profiling/kernels.sql"


def read_events(processor, path):
    result = subprocess.run(
        [str(processor), "query", "--format", "csv", "-f", str(SQL), str(path)],
        stdout=subprocess.PIPE, check=True, text=True,
    )
    return list(csv.DictReader(io.StringIO(result.stdout)))


def match_kernels(tagged, cuda):
    """Memory transfers can differ under instrumentation. Never pair them by index."""
    kernels = [e for e in tagged if e["category"] == "kernel"]
    count = sum(e["category"] == "kernel" for e in cuda)
    if not kernels or len(kernels) != count:
        raise ValueError(f"Different or empty kernel sequences: {len(kernels)} vs {count}")
    labels = []
    sequence = iter(kernels)
    for i, event in enumerate(cuda):
        if event["category"] != "kernel":
            labels.append({"phase": "transfers", "component": "memory"})
            continue
        label = next(sequence)
        if label["signature"] != event["signature"]:
            raise ValueError(f"Different kernel signature at GPU event {i}")
        labels.append(label)
    return labels


def breakdown(labels, cuda):
    """Use labels from the full trace and durations from the lighter trace."""
    times = defaultdict(Counter)
    counts = Counter()
    gaps = []
    end = int(cuda[0]["ts"])
    for label, event in zip(labels, cuda, strict=True):
        start, duration = int(event["ts"]), int(event["dur"])
        if start < end or duration < 0:
            raise ValueError("Overlapping or incomplete GPU events require a different time model")
        if start > end:
            gaps.append(start - end)
        end = start + duration
        group = label["component"]
        counts[group] += 1
        times[label["phase"]][group] += duration
    totals = sum(times.values(), Counter())
    return {
        "event_counts": dict(counts),
        "phase_ms": {k: {g: ns / 1e6 for g, ns in v.items()} for k, v in times.items()},
        "total_ms": {k: ns / 1e6 for k, ns in totals.items()},
        "gpu_busy_ms": totals.total() / 1e6,
        "internal_gaps_ms": sum(gaps) / 1e6,
        "max_gap_ms": max(gaps, default=0) / 1e6,
        "gaps_over_100us": sum(x >= 100_000 for x in gaps),
    }


def amdahl(profile, baseline_ms):
    targets = sum(profile["total_ms"][k] for k in ("mlp", "attention"))
    fraction = targets / baseline_ms
    if not 0 < fraction < 1:
        raise ValueError("Check trace coverage and the unprofiled reference")
    return {"target_ms": targets, "fraction": fraction, "speedup_2x": 1 / (1 - fraction / 2),
            "speedup_limit": 1 / (1 - fraction)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Run JSON produced with --profile")
    parser.add_argument("--processor", default=str(ROOT / ".tools/trace_processor_shell"))
    parser.add_argument("--plot", type=Path, help="Save a stacked GPU timeline as SVG")
    args = parser.parse_args()
    run = json.loads(args.report.read_bytes())
    metrics = {p["name"]: p["metrics"] for p in run["phases"]}
    trace = metrics["profile"]
    baseline = metrics["inference"]["timing"]["action_ms"]["median"]
    directory = args.report.parents[2] / "traces"
    tagged = read_events(args.processor, directory / trace["trace"])
    cuda = read_events(args.processor, directory / trace["cuda_trace"])
    labels = match_kernels(tagged, cuda)
    result = breakdown(labels, cuda)
    result.update(
        run_id=args.report.stem, task=run["config"]["task"], output_tokens=trace["output_tokens"],
        prompt_tokens=trace["prompt_tokens"], unprofiled_ms=baseline,
        annotated_ms=trace["action_ms"], cuda_trace_ms=trace["cuda_trace_action_ms"],
        annotated_events=dict(Counter(e["category"] for e in tagged)),
        cuda_events=dict(Counter(e["category"] for e in cuda)),
        amdahl=amdahl(result, baseline),
    )
    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        args.plot.write_text(timeline(labels, cuda, result["task"], result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
