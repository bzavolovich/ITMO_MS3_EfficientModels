"""Development-set quality, memory and paired timings before GEMV and CUDA Graphs."""

import argparse
import csv
from pathlib import Path

from src.profiling.figure import BLUE, GREY, ORANGE, Figure, number, scale


def comparison(rows):
    if [r["variant"] for r in rows] != ["BF16", "G128", "G64"]:
        raise ValueError("Expected BF16, G128 and G64")
    tasks, = {r["tasks"] for r in rows}
    timed, = {r["paired_tasks"] for r in rows}
    repeats, = {r["repeats"] for r in rows}
    budget, = {r["budget"] for r in rows}
    split, = {r["split"] for r in rows}
    fig = Figure(1080, 530, f"GUI-Owl 2B на ScreenSpot-V2, {split}",
                 f"BF16 и W4A16 GEMM для 196 проекций. Лимит {budget} визуальных токенов. "
                 f"Точность и пик памяти по {tasks} заданиям. Медианы времени по {timed} "
                 f"общим заданиям, число проходов — {repeats}.")
    labels = ("BF16", "INT4, G = 128", "INT4, G = 64")
    fig.rows(153, (76, 134, 192), labels)
    fig.rows(153, (334, 392, 450), labels)
    panels = [
        ("A", "Точность, %", "hit_rate", 100, [70, 75, 80, 85, 90], 2),
        ("B", "До действия, мс", "paired_action_ms_median", 1, [700, 750, 800, 850, 900, 950], 1),
        ("C", "Пик памяти, ГиБ", "inference_peak_allocated_bytes", 2**-30, [2, 3, 4, 5], 2),
    ]
    for j, (letter, title, key, multiplier, ticks, digits) in enumerate(panels):
        x = 153 + 316 * j
        fig.panel(x, 27, letter, title)
        fig.estimates(x, 47, 264, 174, [float(r[key]) * multiplier for r in rows], ticks, digits)

    stages = [("D", "Энкодер", "vision"), ("E", "Prefill", "prefill"), ("F", "Decode", "decode")]
    times = [[float(r[f"paired_{key}_ms_median"]) for r in rows] for _, _, key in stages]
    ticks = scale([v for panel in times for v in panel], [0, 150, 300, 450, 600])
    for j, ((letter, name, _), values) in enumerate(zip(stages, times)):
        x = 153 + 316 * j
        fig.panel(x, 285, letter, name + ", мс")
        pos = fig.axis(x, 305, 264, 174, ticks)
        for i, (v, color) in enumerate(zip(values, (GREY, BLUE, ORANGE))):
            fig.rect(x, 323 + 58 * i, pos(v) - x, 22, color, number(v) + " мс")
    return fig.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open(newline="") as file:
        args.output.write_text(comparison(list(csv.DictReader(file))))


if __name__ == "__main__":
    main()
