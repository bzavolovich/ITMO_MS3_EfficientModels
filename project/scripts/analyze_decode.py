"""Attribute CUDA gaps between consecutive lm_head calls on the pinned 2B stack."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

GPU = ("kernel", "gpu_memcpy", "gpu_memset")
CPU = ("cuda_runtime", "cuda_driver")


def end(event):
    return event["ts"] + event["dur"]


def decode_steps(events, tokens, projection, graphs):
    """GPU durations use only GPU timestamps. Match enqueue calls by correlation ID."""
    gpu = sorted((e for e in events if e.get("cat") in GPU), key=lambda e: e["ts"])
    cpu = {e["args"]["correlation"]: e for e in events if e.get("cat") in CPU}
    # This cuBLAS launch writes the 151936 logits, once per token (including prefill).
    heads = [i for i, e in enumerate(gpu) if e["name"].startswith("void gemv2T_kernel")
             and e["args"]["grid"] == [18992, 1, 1]]
    if len(heads) != tokens or tokens < 2:
        raise ValueError("Expected one matching lm_head per generated token")
    window = gpu[heads[0]:heads[-1] + 1]
    if len({(e["args"]["device"], e["args"]["stream"]) for e in window}) != 1:
        raise ValueError("Concurrent streams require an interval union")
    syncs = [e for e in cpu.values() if e["name"] == "cudaStreamSynchronize"]
    for a, b in zip(heads, heads[1:]):
        launches = set()
        stats = Counter()
        digest = hashlib.sha256()
        frontier = end(gpu[a])
        for event in gpu[a + 1:b + 1]:
            if event["dur"] < 0:
                raise ValueError("Truncated GPU activity")
            # CUPTI can report overlapping nodes in a graph. Use the union.
            gap = max(0, event["ts"] - frontier)
            overlap = min(event["dur"], max(0, frontier - event["ts"]))
            frontier = max(frontier, end(event))
            stats["gap_us"] += gap
            stats["busy_us"] += event["dur"] - overlap
            stats["overlap_us"] += overlap
            stats["gaps_ge_10us"] += int(gap >= 10)
            if event["cat"] != "kernel":
                stats["transfers"] += 1
                continue
            args = event["args"]
            launches.add(args["correlation"])
            stats["kernels"] += 1
            digest.update(str((event["name"], args["grid"], args["block"])).encode())
            if event["name"] == projection:
                stats["projections"] += 1
                stats["projection_us"] += event["dur"]
                stats["gap_before_projection_us"] += gap
        calls = Counter(cpu[i]["name"] for i in launches)
        if any("Launch" not in name for name in calls):
            raise ValueError("Unmatched GPU kernel launch")
        if (calls["cudaGraphLaunch"] != (56 if graphs else 0)
                or (projection and stats["projections"] != 196)):
            raise ValueError("Missing projection or graph replay")
        first, last = (cpu[gpu[i]["args"]["correlation"]] for i in (a, b))
        waits = [e for e in syncs if first["ts"] < e["ts"] < last["ts"]]
        yield dict(kernels=stats["kernels"], launches=len(launches), graphs=calls["cudaGraphLaunch"],
                   transfers=stats["transfers"], stream_syncs=len(waits),
                   stream_sync_us=sum(e["dur"] for e in waits), busy_us=stats["busy_us"],
                   gap_us=stats["gap_us"], overlap_us=stats["overlap_us"], gaps_ge_10us=stats["gaps_ge_10us"],
                   projections=stats["projections"], projection_us=stats["projection_us"],
                   gap_before_projection_us=stats["gap_before_projection_us"],
                   signature=digest.hexdigest())


def analyze(path):
    run = json.loads(path.read_bytes())
    cfg = run["config"]
    if run["status"] != "ok" or not cfg["trace_decode"]:
        raise ValueError("Expected a successful --trace-decode run")
    result = next(p["metrics"] for p in run["phases"] if p["name"] == "profile")
    trace = path.parents[2] / "traces" / result["cuda_trace"]
    with gzip.open(trace) as f:
        events = json.load(f)["traceEvents"]
    projection = None
    if "quantization" in cfg:
        projection = "_gemv" if "gemv" in cfg else "_gemm"
    steps = list(decode_steps(events, result["output_tokens"], projection, cfg.get("decode_mode") == "graph"))
    if len({s["kernels"] for s in steps}) != 1:
        raise ValueError("Incomplete or variable kernel counts between decode steps")
    return dict(run_id=path.stem, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    args = parser.parse_args()
    for path in sorted(args.profiles.glob("*/raw/*/*.json")):
        result = analyze(path)
        (path.parents[2] / "steps.json").write_text(json.dumps(result, indent=2) + "\n")
        print(path.parents[2].name, len(result["steps"]), "steps", flush=True)


if __name__ == "__main__":
    main()
