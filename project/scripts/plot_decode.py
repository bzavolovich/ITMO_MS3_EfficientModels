"""GPU trace activity and paired inference results, shown on separate axes."""

import argparse
import csv
from pathlib import Path

from src.profiling.figure import BLUE, GREY, SKY, Figure, number, scale


def chart(profile_rows, timings):
    prof = {(r["weight"], r["mode"]): r for r in profile_rows}
    runs = {(r["weight"], r["mode"]): r for r in timings}
    task, = {r["task"] for r in profile_rows}
    steps, = {int(r["steps"]) for r in profile_rows}
    tasks, = {r["paired_tasks"] for r in timings}
    names = ("BF16", "G128", "G64")
    fig = Figure(1120, 747, "CUDA Graphs при генерации",
                 f"A, B — трасса {task}, {steps} шагов decode. Вызовы CUDA Graphs "
                 f"учтены в числе запусков. C, D — медианы по {tasks} общим заданиям "
                 "ScreenSpot-V2 без профайлера.")

    fig.panel(293, 30, "A", "Трасса GPU, мс")
    fig.panel(780, 30, "B", "Запуски на шаг")
    fig.key(295, 64, BLUE, "Работа GPU")
    fig.key(469, 64, SKY, "Паузы")
    totals = [float(r["busy_ms"]) + float(r["gap_ms"]) for r in prof.values()]
    calls = [int(r["launches_per_step"]) for r in prof.values()]
    time = fig.axis(293, 85, 411, 313, scale(totals, [0, 200, 400, 600, 800]))
    launch = fig.axis(780, 85, 300, 313, scale(calls, [0, 500, 1000, 1500, 2000]))
    y = 103
    for weight, label in zip(names, ("BF16", "G = 128", "G = 64")):
        if weight == "BF16":
            series = [("eager", "Eager"), ("graph", "CUDA Graphs")]
        else:
            series = [("gemm", "GEMM"), ("eager", "GEMV"), ("graph", "GEMV + CUDA Graphs")]
        fig.text(14, y + 17 * (len(series) - 1) + 6, label)
        for mode, name in series:
            row = prof[weight, mode]
            busy, gap = float(row["busy_ms"]), float(row["gap_ms"])
            count = int(row["launches_per_step"])
            fig.text(279, y + 6, name, "end")
            fig.rect(293, y - 10, time(busy) - 293, 20, BLUE, number(busy) + " мс")
            fig.rect(time(busy), y - 10, time(busy + gap) - time(busy), 20, SKY, number(gap) + " мс")
            fig.rect(780, y - 10, launch(count) - 780, 20, GREY, str(count))
            y += 34
        y += 17

    # Same inputs, measured without the profiler. Connect only like-for-like estimates.
    fig.panel(198, 480, "C", "До действия, мс")
    fig.panel(690, 480, "D", "Decode, токенов/с")
    fig.rows(198, (531, 582, 633), ("BF16", "GEMV, G = 128", "GEMV, G = 64"))
    fig.marker(494, 721, 0)
    fig.text(510, 727, "Eager")
    fig.marker(608, 721, 2)
    fig.text(624, 727, "CUDA Graphs")
    for x, key, ticks in [(198, "action_ms", [600, 650, 700, 750, 800, 850, 900]),
                          (690, "decode_tps", [60, 70, 80, 90, 100, 110, 120])]:
        pos = fig.axis(x, 506, 390, 153, scale([float(r[key]) for r in timings], ticks))
        for i, w in enumerate(names):
            y = 531 + i * 51
            a, b = (float(runs[w, mode][key]) for mode in ("eager", "graph"))
            fig.line(pos(a), y, pos(b), y, "#899198", 2)
            fig.marker(pos(a), y, 0, number(a))
            fig.marker(pos(b), y, 2, number(b))
    return fig.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.profiles.open(newline="") as a, args.inference.open(newline="") as b:
        args.output.write_text(chart(list(csv.DictReader(a)), list(csv.DictReader(b))))


if __name__ == "__main__":
    main()
