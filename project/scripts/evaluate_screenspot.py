"""Score saved GUI-Owl responses without loading model weights or requiring CUDA."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw

from src.evaluation.grounding import SIZE_CUTS, evaluate, summarize
from src.evaluation.screenspot import DATA, DATASET, REVISION, ROOT, SPLITS, SPLIT_NAMES, load_tasks


def draw_overlay(image_path: Path, row: dict, output: Path):
    """Plot the source annotation and projected prediction at native resolution."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if image.size != tuple(row["image_wh"]):
        raise ValueError(f"{image_path}: screenshot size differs from the manifest")
    stroke = max(2, round(min(image.size) / 400))
    draw = ImageDraw.Draw(image)
    x, y, w, h = row["bbox_xywh"]
    draw.rectangle((x - 1, y - 1, x + w + 1, y + h + 1), outline="black", width=stroke + 2)
    draw.rectangle((x, y, x + w, y + h), outline="#00daff", width=stroke)
    if row["point_px"] is not None:
        px, py = row["point_px"]
        cx, cy = min(round(px), image.width - 1), min(round(py), image.height - 1)
        color = "#22ed68" if row["status"] == "hit" else "#ff3043"
        radius = stroke * 3
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill=color, outline="black", width=2)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with id and response")
    parser.add_argument("--split", choices=SPLIT_NAMES, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/raw/screenspot-v2")
    parser.add_argument("--overlays", nargs="+", default=[], metavar="ID",
                        help="Save annotated screenshots for the specified task IDs")
    args = parser.parse_args()
    tasks = load_tasks(args.split, args.data_dir)
    unknown = set(args.overlays) - {t.id for t in tasks}
    if unknown:
        parser.error(f"Overlay IDs outside {args.split}: {sorted(unknown)}")
    content = args.predictions.read_bytes()
    predictions = (json.loads(line) for line in content.splitlines() if line.strip())
    rows = evaluate(tasks, predictions)
    dev = set(json.loads(SPLITS.read_bytes())["dev"])
    summary = {
        "dataset": DATASET, "revision": REVISION, "split": args.split,
        "screenshots": len({t.screen_id for t in tasks}),
        "dev_overlap": sum(t.id in dev for t in tasks),
        "predictions": str(args.predictions),
        "predictions_sha256": hashlib.sha256(content).hexdigest(),
        "size_cuts": SIZE_CUTS,
        **summarize(rows),
    }
    out = args.output_dir / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (out / "scores.jsonl").open("w") as scores:
        for task, row in zip(tasks, rows, strict=True):
            print(json.dumps(row), file=scores)
            if task.id in args.overlays:
                name = f"{task.id}-{row['status']}.png"
                draw_overlay(task.image_path(args.data_dir), row, out / name)
    overall = summary["overall"]
    counts = overall["counts"]
    print(f"{args.split}: {counts['hit']}/{overall['total']} hits ({overall['hit_rate']:.2%}), "
          f"{overall['invalid_rate']:.2%} invalid responses, {summary['dev_overlap']} also in dev")
    print(counts)
    print(out)


if __name__ == "__main__":
    main()
