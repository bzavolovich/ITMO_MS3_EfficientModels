"""Storage cost of the BF16 scales and INT4 reconstruction errors."""

import argparse
import csv
from pathlib import Path

from scripts.summarize_int4 import SCHEMES
from src.profiling.figure import BLUE, SKY, GREY, Figure, number, scale


def comparison(rows):
    if [r["group_size"] for r in rows] != list(map(str, SCHEMES)):
        raise ValueError("Expected one row for each scheme in the summary CSV")
    packed, = {int(r["packed_bytes"]) / 2**20 for r in rows}
    bf16, = {int(r["bf16_bytes"]) / 2**20 for r in rows}
    task, = {r["task"] for r in rows}
    fig = Figure(1080, 395, "INT4 и размер группы",
                 f"196 проекций, {bf16:g} МиБ в BF16. Помимо масштабов хранятся {packed:g} МиБ "
                 f"кодов INT4. Ошибки выходов измерены на {task}.")
    fig.rows(136, (80, 146, 212, 278), ["По строкам", "G = 128", "G = 64", "G = 32"])
    panels = [
        ("A", "Объём масштабов, МиБ", ["scale_bytes"], 2**-20, [0, 20, 40, 60, 80, 100]),
        ("B", "MSE весов (×10⁻⁵)", ["weight_mse"], 1e5, [0, 1, 2, 3, 4]),
        ("C", "MSE выходов", ["prefill_mse", "decode_mse"], 1, [0, 0.3, 0.6, 0.9, 1.2]),
    ]
    for j, (letter, label, keys, factor, ticks) in enumerate(panels):
        x = 136 + 315 * j
        fig.panel(x, 27, letter, label)
        values = [[float(r[k]) * factor for k in keys] for r in rows]
        pos = fig.axis(x, 47, 275, 264, scale(sum(values, []), ticks))
        for i, group in enumerate(values):
            y = 80 + 66 * i
            if len(group) == 1:
                fig.rect(x, y - 12, pos(group[0]) - x, 24, GREY, number(group[0], 3))
            else:
                for k, color in enumerate((BLUE, SKY)):
                    fig.rect(x, y - 20 + k * 21, pos(group[k]) - x, 19, color, number(group[k], 3))
    fig.key(805, 377, BLUE, "Prefill")
    fig.key(916, 377, SKY, "Decode")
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
