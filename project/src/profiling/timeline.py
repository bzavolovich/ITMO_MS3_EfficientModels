"""Stack non-overlapping Perfetto events in equal time bins."""

from collections import Counter
from math import floor, log10

from src.profiling.figure import BLUE, Figure, number

COLORS = {
    "vision": ("Энкодер", "url(#vision)"),
    "mlp": ("MLP", BLUE),
    "attention": ("Q, K, V, O", "#7bb0cb"),
    "lm_head": ("lm_head", "#202830"),
    "other": ("Другие ядра", "#c5cace"),
    "memory": ("Копии и memset", "#d7742a"),
    "gap": ("Паузы", "#f1f2f3"),
}


def timeline(labels, events, task, stats):
    start = int(events[0]["ts"])
    span = int(events[-1]["ts"]) + int(events[-1]["dur"]) - start
    bins = [Counter() for _ in range(180)]
    width = span / len(bins)
    decode = None
    for label, event in zip(labels, events, strict=True):
        left = int(event["ts"]) - start
        right = left + int(event["dur"])
        if label["phase"] == "decode" and decode is None:
            decode = left
        group = label["component"] if event["category"] == "kernel" else "memory"
        for i in range(int(left / width), min(len(bins), int(right / width) + 1)):
            bins[i][group] += min(right, (i + 1) * width) - max(left, i * width)

    fig = Figure(1180, 413, f"Профиль GPU для GUI-Owl 2B BF16, {task}",
                 f"Доли времени в интервалах по {number(width / 1e6, 2)} мс. "
                 f"Активность GPU за всю трассу — {number(stats['gpu_busy_ms'])} мс, "
                 f"паузы — {number(stats['internal_gaps_ms'])} мс.")
    x0, y0, w, h = 66, 59, 1080, 234
    # Distinguish the encoder from MLP activity even on a greyscale printout.
    fig.parts.append('<defs><pattern id="vision" width="9" height="9" patternUnits="userSpaceOnUse">'
                     '<rect width="9" height="9" fill="#566371"/>'
                     '<path d="M-1 1L1 -1M0 9L9 0M8 10L10 8" stroke="#a2aab1" stroke-width="1.4"/>'
                     '</pattern></defs>')
    fig.text(21, 30, "Доля времени, %", size=20)
    fig.rect(x0, y0, w, h, COLORS["gap"][1])
    fig.parts.append('<g shape-rendering="crispEdges">')
    for i, column in enumerate(bins):
        y = y0 + h
        for key, (_, color) in COLORS.items():
            height = column[key] / width * h
            if height > 0:
                y -= height
                fig.rect(x0 + i * w / len(bins), y, w / len(bins), height, color)
    fig.parts.append("</g>")

    for pct in range(0, 101, 25):
        at = y0 + (1 - pct / 100) * h
        fig.text(x0 - 12, at + 6, pct, "end", 17)
        fig.line(x0 - 6, at, x0, at)
    ms = span / 1e6
    unit = 10 ** floor(log10(ms / 8))
    step = next(k * unit for k in (1, 2, 5, 10) if k * unit >= ms / 8)
    for i in range(floor(ms / step) + 1):
        tick = i * step
        at = x0 + w * tick / ms
        fig.line(at, y0 + h, at, y0 + h + 6)
        fig.text(at, y0 + h + 27, f"{tick:g}".replace(".", ","), "middle", 17)
    fig.line(x0, y0, x0, y0 + h)
    fig.line(x0, y0 + h, x0 + w, y0 + h)
    fig.text(x0 + w / 2, 350, "Время, мс", "middle", 20)
    if decode is not None:
        at = x0 + w * decode / span
        fig.line(at, y0 - 10, at, y0 + h, "white", 3.6)
        fig.line(at, y0 - 10, at, y0 + h, dashed=True)
        fig.text(at, 32, "Начало decode", "middle", 19)
    for x, (name, color) in zip((52, 213, 323, 480, 627, 815, 1031), COLORS.values()):
        fig.key(x, 393, color, name)
    return fig.svg()
