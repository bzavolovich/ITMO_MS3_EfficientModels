"""Local ScreenSpot-V2 tasks and the fixed, screenshot-disjoint evaluation sets."""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/screenspot-v2"
SPLITS = ROOT / "configs/screenspot_v2_splits.json"
DATASET = "OS-Copilot/ScreenSpot-v2"
REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"
PLATFORM_COUNTS = {"desktop": 334, "mobile": 501, "web": 437}
SPLIT_NAMES = ("smoke", "dev", "test", "full")


@dataclass(frozen=True)
class Task:
    id: str
    screen_id: str
    img_filename: str
    width: int
    height: int
    platform: str
    data_type: str
    data_source: str
    instruction: str
    bbox: tuple[int, int, int, int]  # top-left x, y, width, height in original pixels

    def __post_init__(self):
        if self.platform not in PLATFORM_COUNTS or self.data_type not in ("icon", "text"):
            raise ValueError(f"{self.id}: unexpected platform or element type")
        if not self.instruction.strip() or Path(self.img_filename).name != self.img_filename:
            raise ValueError(f"{self.id}: invalid instruction or image name")
        x, y, w, h = self.bbox
        # mobile-0449 extends one pixel past the right edge. Keep the author's xywh.
        right_limit = self.width + (1 if self.id == "mobile-0449" else 0)
        if (not all(type(v) is int for v in self.bbox) or min(x, y) < 0 or min(w, h) <= 0
                or x >= self.width or x + w > right_limit or y + h > self.height):
            raise ValueError(f"{self.id}: invalid bbox {self.bbox} for {self.width}x{self.height}")

    @property
    def area_fraction(self) -> float:
        return self.bbox[2] * self.bbox[3] / (self.width * self.height)

    def image_path(self, data_dir: Path = DATA) -> Path:
        return data_dir / "images" / self.img_filename


def load_tasks(split: str, data_dir: Path = DATA) -> list[Task]:
    """Always evaluate in source order, independently of prediction order."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split}")
    config = json.loads(SPLITS.read_bytes())
    manifest = json.loads((data_dir / "tasks.json").read_bytes())
    if config["revision"] != REVISION or manifest["revision"] != REVISION:
        raise ValueError("ScreenSpot-V2 revision mismatch")
    tasks = []
    for row in manifest["tasks"]:
        row["bbox"] = tuple(row["bbox"])
        tasks.append(Task(**row))
    expected = [f"{p}-{i:04d}" for p, n in PLATFORM_COUNTS.items() for i in range(n)]
    smoke, dev = set(config["smoke"]), set(config["dev"])
    if ([t.id for t in tasks] != expected or (len(dev), len(smoke)) != (150, 20)
            or not smoke < dev < set(expected)):
        raise ValueError("Incomplete or inconsistent ScreenSpot-V2 task IDs")
    groups = {}
    for t in tasks:
        membership = (t.id in dev, t.id in smoke)
        if groups.setdefault(t.screen_id, membership) != membership:
            raise ValueError(f"Screenshot appears in different splits: {t.img_filename}")
    if split == "full":
        return tasks
    selected = {"dev": dev, "smoke": smoke, "test": set(expected) - dev}[split]
    return [t for t in tasks if t.id in selected]
