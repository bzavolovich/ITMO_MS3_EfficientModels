"""ScreenSpot-V2 test results with point estimates on independent scales."""

import argparse
import csv
from pathlib import Path

from src.profiling.figure import Figure


def comparison(rows):
    if [r["variant"] for r in rows] != ["BF16", "ALL_G128", "MLP_G64"]:
        raise ValueError("Expected BF16, full G128, MLP-only G64")
    n, = {int(r["tasks"]) for r in rows}
    screens, = {int(r["screens"]) for r in rows}
    common, = {int(r["paired_tasks"]) for r in rows}
    fig = Figure(1220, 278, "GUI-Owl 2B на ScreenSpot-V2, test",
                 f"Точность и пик выделений PyTorch по {n} заданиям на {screens} скриншотах. "
                 f"Медианы скорости и времени по {common} общим заданиям за два прохода. "
                 "У всех моделей включены CUDA Graphs.")
    fig.rows(251, (77, 137, 197), ("BF16", "INT4 (MLP + Attn), G = 128", "INT4 (MLP), G = 64"))
    panels = [
        ("A", "Точность, %", "hit_rate", 100, [70, 75, 80, 85, 90], 2),
        ("B", "Decode, токенов/с", "decode_tps", 1, [80, 90, 100, 110, 120, 130], 1),
        ("C", "До действия, мс", "action_ms", 1, [620, 640, 660, 680], 1),
        ("D", "Пик памяти, ГиБ", "inference_peak_allocated_bytes", 2**-30, [2, 3, 4, 5], 2),
    ]
    for j, (letter, title, key, multiplier, ticks, digits) in enumerate(panels):
        x = 251 + 247 * j
        fig.panel(x, 27, letter, title)
        fig.estimates(x, 47, 202, 180, [float(r[key]) * multiplier for r in rows], ticks, digits)
    return fig.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary.open(newline="") as file:
        svg = comparison(list(csv.DictReader(file)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg)


if __name__ == "__main__":
    main()
