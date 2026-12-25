"""Single-token projection latency and end-to-end decode throughput."""

import argparse
import csv
from pathlib import Path

from scripts.benchmark_gemm import DECODE_VARIANTS, SHAPES
from src.profiling.figure import GREY, BLUE, SKY, Figure, number, scale


def plot(kernels, inference):
    groups = (128, 64)
    data = {(int(r["group_size"]), r["projection"], r["variant"]): float(r["median_us"])
            for r in kernels}
    rates = {r["variant"]: float(r["paired_decode_tps_median"]) for r in inference}
    samples, = {r["samples"] for r in kernels}
    tasks, = {r["paired_tasks"] for r in inference}
    split, = {r["split"] for r in inference}
    fig = Figure(1130, 438, "GEMV и GEMM при M = 1",
                 f"A, B — медиана по {samples} измерениям на проекцию. "
                 f"C — скорость decode по {tasks} общим заданиям ScreenSpot-V2, {split}.")
    colors = (GREY, SKY, BLUE)
    ticks = scale(list(data.values()), [0, 30, 60, 90, 120])
    fig.rows(132, (87, 163, 239, 315), SHAPES)
    for j, group in enumerate(groups):
        x = 132 + 303 * j
        fig.panel(x, 28, "AB"[j], f"Время, мкс  (G = {group})")
        pos = fig.axis(x, 49, 255, 304, ticks)
        for i, name in enumerate(SHAPES):
            for k, (method, color) in enumerate(zip(DECODE_VARIANTS, colors, strict=True)):
                v = data[group, name, method]
                fig.rect(x, 60 + 76 * i + 19 * k, pos(v) - x, 16, color, number(v, 2) + " мкс")

    fig.panel(833, 28, "C", "Decode, токенов/с")
    pos = fig.axis(833, 49, 260, 304, scale(list(rates.values()), [0, 20, 40, 60, 80, 100]))
    for i, (y, name) in enumerate([(92, "BF16"), (193, "G = 128"), (294, "G = 64")]):
        fig.text(817, y + 6, name, "end")
        if i == 0:
            points = [(y, rates["BF16"], GREY)]
        else:
            prefix = f"G{groups[i-1]}_"
            points = [(y - 14, rates[prefix + "GEMM"], SKY), (y + 14, rates[prefix + "GEMV"], BLUE)]
        for row, value, color in points:
            fig.rect(833, row - 12, pos(value) - 833, 24, color, number(value) + " токенов/с")
    for x, name, color in zip((301, 475, 676), ("PyTorch BF16", "W4A16 GEMM", "W4A16 GEMV"), colors):
        fig.key(x, 418, color, name)
    return fig.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.kernels.open(newline="") as k, args.inference.open(newline="") as m:
        args.output.write_text(plot(list(csv.DictReader(k)), list(csv.DictReader(m))))


if __name__ == "__main__":
    main()
