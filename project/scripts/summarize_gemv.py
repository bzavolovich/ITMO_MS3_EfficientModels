"""Recompute the offline tile selection and the independent M=1 comparison."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.benchmark_gemm import DECODE_VARIANTS, SHAPES, TOLERANCE
from scripts.summarize_gemm import error_stats, summarize_cases
from scripts.summarize_int4 import write_csv
from src.profiling.summary import distribution
from src.quantization.gemv import candidates

GROUPS = (128, 64)


def read_run(path):
    report = json.loads(path.read_bytes())
    phases = {p["name"]: p["metrics"] for p in report["phases"]}
    if report["status"] != "ok" or any(p["status"] != "ok" for p in report["phases"]):
        raise ValueError(f"Incomplete run {path}")
    cfg = report["config"].copy()
    group, gemv = cfg.pop("group_size"), cfg.pop("gemv")
    repeats = cfg.pop("repeats")
    if group not in GROUPS or cfg["tolerance"] != TOLERANCE or repeats < 1:
        raise ValueError("Unexpected GEMV settings")
    gpu = phases["device"]
    cases = {}
    for name, (n, k) in SHAPES.items():
        case, = phases[name]["cases"]
        if case["m"] != 1:
            raise ValueError("Expected a single decode token")
        for timing in case["timings"].values():
            samples = timing["samples_us"]
            if (timing["error"]["count"] != n or len(samples) != repeats
                    or any(t <= 0 or not math.isfinite(t) for t in samples)):
                raise ValueError("Unexpected output or timing samples")
            error_stats([timing["error"]])
        cases[name] = case
    identity = (cfg, report["environment"], gpu["gpu"], gpu["compute_capability"], gpu["driver"],
                phases["load"], phases["capture"], [phases[name]["inputs_sha256"] for name in SHAPES])
    return identity, group, gemv, cases, phases, repeats


def select_tiles(paths):
    table, rows, expected = {}, [], None
    grid = [vars(tile) for tile in candidates()]
    for path in sorted(paths):
        identity, group, gemv, cases, _, repeats = read_run(path)
        if gemv["grid"] != grid or group in table:
            raise ValueError("Unexpected grid or duplicate tuning group")
        if expected is not None and expected != (identity, repeats):
            raise ValueError("Different tuning inputs, environment or settings")
        expected = identity, repeats
        table[group] = {}
        for name, (n, k) in SHAPES.items():
            case = cases[name]
            times = case["timings"]
            if set(times) != {str(i) for i in range(len(grid))}:
                raise ValueError(f"Incomplete search for {name}")
            best = min(range(len(grid)), key=lambda i: median(times[str(i)]["samples_us"]))
            if case["winner"] != str(best) or case["tile"] != grid[best]:
                raise ValueError("Incorrect recorded winner")
            table[group][f"{n}x{k}"] = grid[best]
            for i, tile in enumerate(grid):
                timing = times[str(i)]
                stats = distribution(timing["samples_us"])
                rows.append(dict(group_size=group, projection=name, n=n, k=k, **tile,
                                 selected=i == best, samples=repeats, median_us=stats["median"],
                                 p95_us=stats["p95"], first_ms=timing["first_ms"],
                                 max_tolerance_ratio=timing["error"]["max_tolerance_ratio"],
                                 run_id=path.stem))
    if set(table) != set(GROUPS):
        raise ValueError("Provide one tuning run per group")
    return table, rows, expected[0]


def summarize(paths, table, expected):
    runs = {g: [] for g in GROUPS}
    settings = None
    checks = {}
    seen = set()
    for path in sorted(paths):
        identity, group, gemv, cases, phases, repeats = read_run(path)
        if path.stem in seen or identity != expected or gemv["tiles"] != table[group]:
            raise ValueError("Duplicate run or mismatch with tuning data")
        seen.add(path.stem)
        for name, (n, k) in SHAPES.items():
            case = cases[name]
            if (case["tile"] != table[group][f"{n}x{k}"] or case["quantization"]["count"] != n
                    or set(case["timings"]) != set(DECODE_VARIANTS)):
                raise ValueError("Unexpected tiles or decode variants")
            if settings is not None and settings != (case["gemm_tile"], repeats):
                raise ValueError("Inconsistent GEMM tile or sample size")
            settings = case["gemm_tile"], repeats
        layers = phases["verify"]["layers"]
        steps = len(phases["capture"]["generated_ids"]) - 1
        shapes = Counter(f"{n}x{k}" for n, k in (r["shape"] for r in layers.values()))
        if (steps < 1 or len(layers) != 196 or shapes != phases["load"]["shapes_out_in"]
                or any(r["decode"]["count"] != r["shape"][0] * steps for r in layers.values())
                or checks.setdefault(group, layers) != layers):
            raise ValueError("Incomplete or inconsistent replay of decode inputs")
        runs[group].append((path.stem, cases))
    if not runs[128] or len(runs[128]) != len(runs[64]):
        raise ValueError("Provide equal numbers of independent runs for both groups")
    rows, validation = [], []
    for group, series in runs.items():
        ids, measurements = zip(*series)
        cfg = expected[0]
        base = dict(group_size=group, task=cfg["task"], block=cfg["block"], runs=len(series),
                    run_ids=" ".join(ids))
        for name in SHAPES:
            cases = [run[name] for run in measurements]
            if any(c["quantization"] != cases[0]["quantization"]
                   or any(c["timings"][v]["error"] != cases[0]["timings"][v]["error"]
                          for v in DECODE_VARIANTS) for c in cases[1:]):
                raise ValueError("Numerical results changed between runs")
            stats = list(summarize_cases(base, cases, name, 1, DECODE_VARIANTS))
            gemm = next(s for s in stats if s["variant"] == "w4a16")
            for row in stats:
                row["speedup_vs_gemm"] = gemm["median_us"] / row["median_us"]
                rows.append(row)
        errors = [r["decode"] for r in checks[group].values()]
        validation.append(dict(group_size=group, layers=len(errors), decode_steps=steps,
                               **error_stats(errors)))
    return rows, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory containing gemv_tuning and gemv")
    parser.add_argument("--export-tiles", type=Path, help="Write frozen tiles and print the search CSV")
    parser.add_argument("--validation", type=Path, help="Write the decode replay checks as CSV")
    args = parser.parse_args()
    table, rows, identity = select_tiles((args.raw / "gemv_tuning").glob("*.json"))
    if args.export_tiles:
        args.export_tiles.write_text(json.dumps(table, indent=2) + "\n")
    else:
        rows, validation = summarize((args.raw / "gemv").glob("*.json"), table, identity)
        if args.validation:
            with args.validation.open("w", newline="") as file:
                write_csv(file, validation)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
