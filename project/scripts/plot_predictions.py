"""Render ScreenSpot-V2 test examples from the archived comparison, without inference."""

import argparse
import base64
import json
import subprocess
import tarfile
from collections import Counter
from dataclasses import dataclass
from html import escape
from itertools import combinations
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.summarize_final import VARIANTS, read_trials, timing_sets
from src.evaluation.screenspot import ROOT, load_tasks


@dataclass(frozen=True)
class Example:
    task_id: str
    hits: str  # BF16, full G128, MLP G64
    title: str
    note: str
    crop: tuple[int, int, int]  # left, top and width in original pixels


# Only annotations and framing are curated. All boxes, points and outcomes come from the data.
EXAMPLES = (
    Example("desktop-0327", "111", "Открыть «Карты»",
            "Все три модели попали в значок между «Почтой» и «Фото».", (468, 1658, 256)),
    Example("desktop-0330", "101", "Добавить слайд в PowerPoint",
            "BF16 и MLP G64 попали в New Slide. Точка G128 оказалась над вкладкой Draw.", (68, 0, 516)),
    Example("web-0403", "110", "Выбрать сборку PyTorch для Mac",
            "MLP G64 выбрала соседнюю ячейку Windows. Обе другие точки внутри Mac.", (716, 475, 374)),
    Example("desktop-0194", "011", "Разрешить AirDrop только для контактов",
            "Обе модели INT4 попали в Contacts Only. BF16 указала на переключатель AirDrop.", (378, 0, 720)),
    Example("mobile-0350", "100", "Поменять города отправления и прибытия местами",
            "Только BF16 попала в кнопку обмена. Обе точки INT4 ближе к названиям городов.", (0, 254, 1080)),
    Example("mobile-0238", "001", "Выключить Wi-Fi",
            "MLP G64 попала в Wi-Fi. BF16 указала на мобильные данные, G128 — на громкость.", (0, 244, 1080)),
    Example("mobile-0422", "010", "Включить автозагрузку приложений",
            "Только G128 попала в переключатель. BF16 указала на подпись App Downloads.", (0, 1340, 1170)),
    Example("web-0401", "000", "Сначала показать самые старые записи",
            "BF16 и G128 указали на нужную подпись. В разметке учтён только кружок слева.", (1060, 480, 263)),
)
LABELS = ("BF16", "Полный INT4 · G128", "Только MLP · G64")
COLORS = ("#1465F5", "#FF7700", "#D41786")
INK, GREY, GREEN = "#122942", "#4B627A", "#00E48C"


@dataclass(frozen=True)
class View:
    """Uniform projection from the original screenshot into an SVG viewport."""
    x: float
    y: float
    w: float
    h: float
    scale: float
    left: float = 0
    top: float = 0

    def point(self, x, y):
        return self.x + (x - self.left) * self.scale, self.y + (y - self.top) * self.scale

    def box(self, x, y, w, h):
        return *self.point(x, y), w * self.scale, h * self.scale

    @property
    def bounds(self):
        return self.left, self.top, self.w / self.scale, self.h / self.scale


def views(task, crop):
    tall = task.height > task.width
    h = 570 if tall else 430
    a = View(50, 181, h * task.width / task.height, h, h / task.height)
    x = a.x + a.w + 32
    w = (1170 if tall else 1550) - x
    left, top, width = crop
    b = View(x, a.y, w, h, w / width, left, top)
    if left < 0 or top < 0 or left + width > task.width or top + b.h / b.scale > task.height:
        raise ValueError(f"Crop extends beyond {task.id}")
    return a, b


def fmt(n):
    return f"{n:,}".replace(",", " ")


def text(x, y, value, size=20, color=INK, bold=False, end=False):
    return (f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{"end" if end else "start"}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(value)}</text>')


def rect(bounds, style):
    x, y, w, h = bounds
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {style}/>'


def frame(bounds, width):
    return "".join(rect(bounds, f'fill="none" stroke="{color}" stroke-width="{width * k}"')
                   for k, color in ((1.75, "#10273B"), (1, GREEN)))


def marker(i, x, y, radius):
    # The same centres and shapes are used in the zoom, native export and legend.
    shape = ('<circle r="1"', '<rect x="-.9" y="-.9" width="1.8" height="1.8" rx=".17"',
             '<path d="M0 -1.25 L1.25 0 0 1.25 -1.25 0 Z"')[i]
    return (f'<g transform="translate({x} {y}) scale({radius})" stroke-linejoin="round">'
            f'{shape} fill="{INK}" stroke="{INK}" stroke-width=".75"/>'
            f'{shape} fill="white" stroke="white" stroke-width=".52"/>'
            f'{shape} fill="{COLORS[i]}"/></g>')


def start_svg(task, width, height):
    path = task.image_path()
    with Image.open(path) as source:
        if source.size != (task.width, task.height) or source.format not in ("JPEG", "PNG"):
            raise ValueError(f"Unexpected screenshot for {task.id}")
        mime = source.format.lower()
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<title>{task.id} · {escape(task.instruction)}</title>',
            f'<defs><image id="screen" width="{task.width}" height="{task.height}" '
            f'xlink:href="data:image/{mime};base64,{data}"/></defs>',
            '<g font-family="Arial, sans-serif">']


def screenshot(view):
    x, y, w, h = view.bounds
    return (f'<svg x="{view.x}" y="{view.y}" width="{view.w}" height="{view.h}" '
            f'viewBox="{x} {y} {w} {h}" overflow="hidden"><use xlink:href="#screen"/></svg>')


def annotations(view, task, scores, native=False):
    points = [view.point(*s["point_px"]) for s in scores]
    gap = min(dist(p, q) for p, q in combinations(points, 2))
    radius = min(gap / 3.35, max(5, min(task.width, task.height) / 130)) if native else 10
    x, y, w, h = view.box(*task.bbox)
    if not native and (gap < 3.2 * radius or not all(
            view.x + pad <= u <= view.x + view.w - pad and view.y + pad <= v <= view.y + view.h - pad
            for u, v, pad in [(x, y, 5), (x+w, y+h, 5), *((u, v, 16) for u, v in points)])):
        raise ValueError(f"Clipped or overlapping annotations for {task.id}")
    return [frame((x, y, w, h), min(4, radius * .6) if native else 4),
            *(marker(i, u, v, radius) for i, (u, v) in enumerate(points))]


def native_svg(task, scores):
    view = View(0, 0, task.width, task.height, 1)
    return "".join([*start_svg(task, task.width, task.height), screenshot(view),
                    *annotations(view, task, scores, native=True), "</g></svg>"])


def panel_svg(task, scores, example, index, frequency, total):
    a, b = views(task, example.crop)
    tall = task.height > task.width
    svg = start_svg(task, 1600, 900)
    svg += [rect((0, 0, 1600, 900), 'fill="#F7F9FC"'),
            text(50, 46, f"GUI-Owl 1.5 2B     /     ScreenSpot-V2     /     test     /     {task.id}",
                 19, GREY, True),
            text(1550, 46, f"{index:02}   /   {len(EXAMPLES):02}", 20, GREY, True, True),
            text(50, 108, example.title, 44, bold=True),
            text(51, 149, task.instruction, 24, GREY),
            frame((1302, 130, 32, 20), 3), text(1349, 148, "Цель по разметке", 22, bold=True),
            screenshot(a)]
    # White outline on the overview is the exact viewport of the enlarged fragment.
    x, y, w, h = a.box(*b.bounds)
    svg.append(f'<path d="M{a.x} {a.y} h{a.w} v{a.h} h{-a.w} Z M{x} {y} h{w} v{h} h{-w} Z" '
               'fill-rule="evenodd" fill="#071C31" opacity=".24"/>')
    svg += [rect((x, y, w, h), 'stroke="#132E48" stroke-width="5" fill="none"'),
            rect((x, y, w, h), 'stroke="white" stroke-width="3" fill="none"'),
            screenshot(b), *annotations(b, task, scores)]
    for v in (a, b):
        svg.append(rect((v.x, v.y, v.w, v.h), 'stroke="#BECDDB" stroke-width="1" fill="none"'))
    for i, score in enumerate(scores):
        x, y = (1220, 265 + 174 * i) if tall else (68 + 508 * i, 677)
        u, v = score["point_1000"]
        hit = score["status"] == "hit"
        svg += [marker(i, x, y - 9, 11), text(x + 32, y, LABELS[i], 26, bold=True),
                text(x + 32, y + 37, "Попадание" if hit else "Промах", 22,
                     "#056851" if hit else "#B32E27", True),
                text(x + 172, y + 37, f"({u}, {v})", 21, GREY)]
    svg += ['<path d="M50 777 H1550" stroke="#C4D1DF" stroke-width="2"/>',
            text(50, 831, example.note, 25, bold=True),
            text(50, 869, "Координаты кликов в шкале 0–1000. Белая рамка показывает увеличенную область.",
                 18, GREY),
            text(1550, 831, f"{frequency} из {fmt(total)}", 27, bold=True, end=True),
            text(1550, 869, "с тем же исходом", 18, GREY, end=True),
            "</g></svg>"]
    return "".join(svg)


def render(svg, path, width):
    # Only the SVG assembled above enters the renderer. The largest embedded PNG
    # exceeds libxml's default 10 MB limit on a single base64 attribute.
    subprocess.run(["rsvg-convert", "--unlimited", "--width", str(width), "--output", str(path)],
                   input=svg.encode(), check=True)


def select(tasks, runs, examples=EXAMPLES):
    common, _ = timing_sets(runs)
    selected = {}
    counts = Counter()
    for i in common:
        scores = [runs[name][0].scores[i] for name in VARIANTS]
        signature = "".join("1" if s["status"] == "hit" else "0" for s in scores)
        counts[signature] += 1
        selected[tasks[i].id] = i, scores, signature
    if Counter(e.hits for e in examples) != Counter({key: 1 for key in counts}):
        raise ValueError("Expected exactly one example per observed hit pattern")
    for example in examples:
        i, scores, signature = selected[example.task_id]
        task = tasks[i]
        if signature != example.hits:
            raise ValueError(f"Outcome changed for {task.id}")
        # Scoring uses an outward-rounded 0–1000 box. Avoid illustrations where
        # this changes the answer relative to the original pixel annotation.
        x, y, w, h = task.bbox
        for name, score in zip(VARIANTS, scores, strict=True):
            trials = runs[name]
            if (any(t.scores[i] != score for t in trials)
                    or any('"left_click"' not in t.records[i]["response"] for t in trials)):
                raise ValueError(f"Expected repeated clicks for {task.id} in {name}")
            u, v = score["point_px"]
            if (x <= u <= x + w and y <= v <= y + h) != (score["status"] == "hit"):
                raise ValueError(f"Rounding-sensitive example {task.id}")
        yield example, task, scores, counts[signature], len(common)


def gallery(rows):
    links, figures = [], []
    for n, row in enumerate(rows, 1):
        title = escape(row["title"])
        alt = escape(row["note"])
        links.append(f'<a href="#case-{n}" title="{title}" aria-label="{title}">{n}</a>')
        figures.append(f'<section id="case-{n}"><a href="{row["file"]}">'
                       f'<img src="{row["file"]}" alt="{title}. {alt}"></a></section>')
    return """<!doctype html>
<html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GUI-Owl 2B · Клики на ScreenSpot-V2</title>
<style>
html { scroll-snap-type: y proximity; background:#152539; }
body { margin:0; font: bold 16px Arial,sans-serif; }
nav { position:fixed; bottom:0; width:100%; display:flex; justify-content:center; background:#152539; }
nav a { color:white; text-decoration:none; padding:13px min(2.5vw,22px); }
nav a:hover, nav a:focus { background:#375887; }
section { display:grid; place-items:center; height:100vh; scroll-snap-align:start; break-after:page; }
section a { display:block; margin-bottom:48px; }
img { display:block; max-width:100vw; max-height:calc(100vh - 48px); }
@media print { nav { display:none; } section a { margin:0; } }
</style>
<nav aria-label="Примеры">""" + "".join(links) + "</nav>\n<main>" + "\n".join(figures) + "</main></html>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/final_runs.tar.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/examples")
    parser.add_argument("--native", type=Path, help="Also export full-size overlays in this directory")
    parser.add_argument("--zip", type=Path, help="Bundle the gallery and any native overlays")
    args = parser.parse_args()
    if args.native and args.native.resolve() == args.output.resolve():
        parser.error("Choose separate directories for the gallery and full-size screenshots")
    tasks = load_tasks("test")
    with TemporaryDirectory() as tmp, tarfile.open(args.archive) as archive:
        archive.extractall(tmp, filter="data")
        runs = read_trials(Path(tmp), tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.native:
        args.native.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (example, task, scores, freq, total) in enumerate(select(tasks, runs), start=1):
        file = f"{index:02}-{task.id}.png"
        render(panel_svg(task, scores, example, index, freq, total), args.output / file, 1920)
        if args.native:
            render(native_svg(task, scores), args.native / file, task.width)
        rows.append(dict(file=file, id=task.id, title=example.title, instruction=task.instruction,
                         note=example.note, frequency=freq, paired_tasks=total,
                         image_wh=[task.width, task.height], bbox_xywh=task.bbox,
                         predictions={name: {k: score[k] for k in ("point_1000", "point_px", "status")}
                                      for name, score in zip(VARIANTS, scores, strict=True)}))
        print(file, example.hits, freq, flush=True)
    (args.output / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    (args.output / "index.html").write_text(gallery(rows))
    if args.zip:
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.zip, "w") as bundle:
            for file in ("index.html", "predictions.json", *(r["file"] for r in rows)):
                bundle.write(args.output / file, file)
            if args.native:
                for row in rows:
                    bundle.write(args.native / row["file"], "native/" + row["file"])


if __name__ == "__main__":
    main()
