"""Download, verify and index the pinned ScreenSpot-V2 release."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from random import Random
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

from src.evaluation.screenspot import (
    DATA, DATASET, PLATFORM_COUNTS, REVISION, SPLITS, Task, load_tasks,
)

ARCHIVE = "screenspotv2_image.zip"
SHA256 = {
    "screenspot_desktop_v2.json": "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4",
    "screenspot_mobile_v2.json": "fdd1595b64179e31407eed5929fa12e80adc6ba2ee372a3802d36da379ea1825",
    "screenspot_web_v2.json": "3e89e245d69f56a8e8f430917dc02f95b6fc36f8c8f2836c2cafe4dad10e823d",
    ARCHIVE: "750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee",
}


def fetch(raw: Path, offline: bool):
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = raw / name
        source = path
        if not path.is_file():
            if offline:
                raise FileNotFoundError(f"Missing offline file: {path}")
            source = raw / (name + ".part")
            print(f"Downloading {name}", flush=True)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=90) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        with source.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {source}")
        if source != path:
            source.replace(path)


def extract_image(archive: ZipFile, path: Path) -> tuple[str, int, int]:
    data = archive.read(f"screenspotv2_image/{path.name}")
    with Image.open(BytesIO(data)) as image:
        # Group the same pixels even under different names or compression.
        digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
        digest.update(image.convert("RGB").tobytes())
        width, height = image.size
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
    return digest.hexdigest(), width, height


def index_tasks(data_dir: Path) -> list[Task]:
    raw = data_dir / "raw"
    images = data_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    screens = {}
    tasks = []
    with ZipFile(raw / ARCHIVE) as archive:
        for platform in PLATFORM_COUNTS:
            rows = json.loads((raw / f"screenspot_{platform}_v2.json").read_bytes())
            for index, row in enumerate(rows):
                name = row.pop("img_filename")
                if Path(name).name != name or Path(name).suffix not in (".png", ".jpg"):
                    raise ValueError(f"Unexpected image name: {name!r}")
                if name not in screens:
                    screens[name] = extract_image(archive, images / name)
                screen_id, width, height = screens[name]
                row["bbox"] = tuple(row["bbox"])
                tasks.append(Task(f"{platform}-{index:04d}", screen_id, name, width, height,
                                  platform, **row))
    return tasks


def sample_groups(tasks: list[Task], size: int, seed: int) -> list[Task]:
    """Largest-remainder quotas by platform × type. Never split an RGB image."""
    counts = Counter((t.platform, t.data_type) for t in tasks)
    remaining = Counter({k: n * size // len(tasks) for k, n in counts.items()})
    order = sorted(counts, key=lambda k: counts[k] * size % len(tasks), reverse=True)
    remaining.update(order[:size - remaining.total()])

    groups = defaultdict(list)
    for task in tasks:
        groups[task.screen_id].append(task)
    shuffled = list(groups.values())
    Random(seed).shuffle(shuffled)
    selected = []
    for group in shuffled:
        required = Counter((t.platform, t.data_type) for t in group)
        if required <= remaining:
            remaining.subtract(required)
            selected.extend(group)
    if remaining.total():
        raise ValueError(f"Cannot fill quotas with whole screenshots: {remaining}")
    return sorted(selected, key=lambda t: t.id)


def make_splits(tasks: list[Task], seed: int = 2026) -> dict:
    dev = sample_groups(tasks, 150, seed)
    smoke = sample_groups(dev, 20, seed)
    return {"revision": REVISION, "seed": seed,
            "smoke": [t.id for t in smoke], "dev": [t.id for t in dev]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--offline", action="store_true", help="Use only files in raw/")
    args = parser.parse_args()

    fetch(args.data_dir / "raw", args.offline)
    print("Checking screenshots and annotations...", flush=True)
    tasks = index_tasks(args.data_dir)
    splits = make_splits(tasks)
    if splits != json.loads(SPLITS.read_bytes()):
        raise ValueError("Generated split does not match the frozen ScreenSpot-V2 IDs")
    manifest = {"revision": REVISION, "tasks": [asdict(t) for t in tasks]}
    path = args.data_dir / "tasks.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{path}: {len(tasks)} tasks, {len({t.screen_id for t in tasks})} unique screenshots")
    for split in ("smoke", "dev", "test"):
        selected = load_tasks(split, args.data_dir)
        print(f"{split}: {len(selected)} tasks, {len({t.screen_id for t in selected})} screenshots")


if __name__ == "__main__":
    main()
