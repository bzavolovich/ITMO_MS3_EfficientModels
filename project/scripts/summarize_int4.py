"""Check paired INT4 runs and recompute element-weighted errors and storage."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from src.profiling.summary import distribution

SCHEMES = ("row", 128, 64, 32)


def aggregate(layers):
    totals = {key: sum(layer[key] for layer in layers)
              for key in ("bf16_bytes", "packed_bytes", "scale_bytes", "padding_bits")}
    totals["int4_bytes"] = totals["packed_bytes"] + totals["scale_bytes"]
    totals["compression"] = totals["bf16_bytes"] / totals["int4_bytes"]
    for name in ("weight", "prefill", "decode"):
        count = sum(layer[name]["count"] for layer in layers)
        totals[f"{name}_count"] = count
        for key, metric in (("abs_sum", "mae"), ("sq_sum", "mse")):
            total = math.fsum(layer[name][key] for layer in layers)
            if not math.isfinite(total) or total < 0:
                raise ValueError(f"Invalid {name} {key}")
            totals[f"{name}_{metric}"] = total / count
    return totals


def check_layer(layer, group, prompt, decode):
    n, k = layer["shape"]
    g = group or k
    if (layer["bf16_bytes"] != 2 * n * k or layer["packed_bytes"] != n * ((k + 1) // 2)
            or layer["scale_bytes"] != 2 * n * ((k + g - 1) // g)
            or layer["padding_bits"] != 4 * n * (k % 2)
            or layer["weight"]["count"] != n * k or layer["prefill"]["count"] != n * prompt
            or layer["decode"]["count"] != n * decode):
        raise ValueError(f"Incorrect storage or element count for {layer['name']}")


def summarize(path):
    report = json.loads(path.read_bytes())
    phases = {p["name"]: p for p in report["phases"]}
    if report["status"] != "ok" or any(p["status"] != "ok" for p in phases.values()):
        raise ValueError(f"Unfinished run {path}")
    cfg = report["config"].copy()
    group = cfg.pop("group_size")
    device, load, capture, verify = (
        phases[k]["metrics"] for k in ("device", "load", "capture", "verify")
    )
    prompt, decode = capture["prompt_tokens"], len(capture["generated_ids"]) - 1
    layers = verify["layers"]
    shapes = Counter(f"{n}x{k}" for n, k in (layer["shape"] for layer in layers))
    if (verify["exact_matches"] != 196 or len(layers) != 196
            or len({layer["name"] for layer in layers}) != 196
            or shapes != load["shapes_out_in"] or not load["tied_embeddings"]):
        raise ValueError(f"Incomplete GUI-Owl verification in {path}")
    for layer in layers:
        check_layer(layer, group, prompt, decode)
    base = dict(run_id=path.stem, group_size=group or "row")
    detail = [dict(**base, name=layer["name"], family=layer["family"],
                   n=layer["shape"][0], k=layer["shape"][1], **aggregate([layer]))
              for layer in layers]
    row = dict(**base, task=cfg["task"], prompt_tokens=prompt, decode_steps=decode,
               exact_matches=verify["exact_matches"], **aggregate(layers))
    if row["bf16_bytes"] != load["projection_bytes"]:
        raise ValueError(f"Projection size mismatch in {path}")
    row["model_bf16_bytes"] = load["weight_bytes"]
    row["model_estimated_bytes"] = load["weight_bytes"] - row["bf16_bytes"] + row["int4_bytes"]
    row["model_saved_pct"] = 100 * (1 - row["model_estimated_bytes"] / load["weight_bytes"])
    for backend in ("torch", "triton"):
        phase = phases[f"quantize_{backend}"]
        samples = phase["metrics"]["samples_ms"]
        timing = distribution(samples)
        if len(samples) != cfg["repeats"] or timing != phase["metrics"]["time_ms"]:
            raise ValueError(f"Invalid {backend} timings in {path}")
        row[f"{backend}_first_ms"] = phases[f"first_{backend}"]["elapsed_s"] * 1000
        for stat in ("median", "p95"):
            row[f"{backend}_{stat}_ms"] = timing[stat]
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            row[f"{backend}_{key}"] = phase[key]
    row["packing_speedup"] = row["torch_median_ms"] / row["triton_median_ms"]
    identity = (cfg, report["environment"], device["gpu"], device["driver"], load, capture,
                [(layer["name"], layer["shape"]) for layer in layers])
    return identity, row, detail


def write_csv(file, rows):
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--layers", type=Path, help="Also write per-projection metrics")
    args = parser.parse_args()
    runs = [summarize(path) for path in args.reports]
    if any(identity != runs[0][0] for identity, _, _ in runs):
        raise ValueError("Model, inputs, generation, environment or measurement settings differ")
    runs.sort(key=lambda run: SCHEMES.index(run[1]["group_size"]))
    if args.layers:
        with args.layers.open("w", newline="") as file:
            write_csv(file, [layer for _, _, layers in runs for layer in layers])
    write_csv(sys.stdout, [row for _, row, _ in runs])


if __name__ == "__main__":
    main()
