"""W4A16 GEMM speedup over PyTorch BF16 on a shared linear colour scale."""

import argparse
import csv
import math
from pathlib import Path

from scripts.benchmark_gemm import SHAPES
from src.profiling.figure import Figure, number


def shade(value, lo, hi):
    # Sequential luminance keeps the ordering visible in a monochrome print.
    t = (value - lo) / (hi - lo)
    pale, dark = (238, 245, 248), (12, 69, 105)
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * t) for a, b in zip(pale, dark))


def heatmap(rows):
    fused = [r for r in rows if r["variant"] == "w4a16"]
    data = {(int(r["group_size"]), r["projection"], int(r["m"])): float(r["speedup"])
            for r in fused}
    ms = sorted({m for _, _, m in data})
    groups = (128, 64)
    expected = {(g, p, m) for g in groups for p in SHAPES for m in ms}
    if (not ms or data.keys() != expected or len(data) != len(fused)
            or any(not math.isfinite(s) or s <= 0 for s in data.values())):
        raise ValueError("Expected a complete grid of positive speedups for both groups")
    task, = {r["task"] for r in fused}
    block, = {r["block"] for r in fused}
    samples, = {r["samples"] for r in fused}
    lo = min(0.2, math.floor(min(data.values()) * 10) / 10)
    hi = max(1.1, math.ceil(max(data.values()) * 10) / 10)
    left, step = 231, 66
    mid = left + step * len(ms) / 2
    fig = Figure(left + step * len(ms) + 24, 487, "Ускорение W4A16 GEMM относительно BF16",
                 f"Блок {block}, {task}. Отношение медиан времени PyTorch BF16 и W4A16 "
                 f"по {samples} измерениям. Числа в ячейках отмечают ускорение выше 1.")
    for panel, group in enumerate(groups):
        y = 48 + panel * 181
        fig.panel(15, y + 15, "AB"[panel], f"G = {group}")
        fig.text(160, y + 15, "N × K", "middle", 17)
        for row, (projection, (n, k)) in enumerate(SHAPES.items()):
            top = y + 28 + row * 34
            fig.text(15, top + 22, projection, size=17)
            fig.text(161, top + 22, f"{n} × {k}", "middle", 16)
            for j, m in enumerate(ms):
                x = left + step * j
                v = data[group, projection, m]
                fig.rect(x, top, step - 1, 33, shade(v, lo, hi), number(v, 3) + "×")
                if v > 1:
                    fig.text(x + step / 2, top + 22, number(v, 2), "middle", 17, color="white")
    fig.text(mid, 27, "Число строк активаций M", "middle", 19)
    for j, m in enumerate(ms):
        fig.text(left + (j + 0.5) * step, 63, m, "middle")
    fig.text(149, 439, "Время BF16 / время W4A16", size=19)
    fig.parts.append(f'<defs><linearGradient id="speedup"><stop stop-color="{shade(lo, lo, hi)}"/>'
                     f'<stop offset="1" stop-color="{shade(hi, lo, hi)}"/></linearGradient></defs>')
    fig.rect(444, 423, 512, 20, "url(#speedup)")
    for i in range(round(lo * 10), round(hi * 10) + 1):
        x = 444 + 512 * (i / 10 - lo) / (hi - lo)
        fig.line(x, 443, x, 450)
        fig.text(x, 470, number(i / 10), "middle", 17, bold=i == 10)
    return fig.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open(newline="") as file:
        args.output.write_text(heatmap(list(csv.DictReader(file))))


if __name__ == "__main__":
    main()
