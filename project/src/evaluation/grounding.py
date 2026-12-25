"""Score GUI-Owl responses on the original ScreenSpot-V2 screenshot geometry."""

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from statistics import fmean

from src.evaluation.screenspot import Task

SIZE_CUTS = (0.005, 0.015)
FAILURES = ("oom", "truncated", "error")
Point = tuple[int, int]


def parse_point(response: str) -> Point | None:
    """Read the final tool call or an unwrapped pair; never invent a default point."""
    text = response.strip()
    if "<tool_call>" in text or "</tool_call>" in text:
        _, start, body = text.rpartition("<tool_call>")
        if not start or "</tool_call>" not in body:
            return None
        text = body.partition("</tool_call>")[0].strip()
        if not text.startswith("{"):
            return None
    if text.startswith("{"):
        try:
            call = json.loads(text)
            args = call["arguments"]
            if call["name"] != "computer_use" or args["action"] not in ("left_click", "mouse_move"):
                return None
            point = args["coordinate"]
        except (KeyError, TypeError, ValueError, RecursionError):
            return None
        if not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point):
            return None
        x, y = point
    else:
        # Author's precedence for free text: last (x, y), otherwise last [x, y].
        pairs = re.findall(r"\(\s*(-?[0-9]+)\s*,\s*(-?[0-9]+)\s*\)", text)
        if not pairs:
            pairs = re.findall(r"\[\s*(-?[0-9]+)\s*,\s*(-?[0-9]+)\s*\]", text)
        if not pairs or any(len(v) > 4 for v in pairs[-1]):
            return None
        x, y = map(int, pairs[-1])
    return (x, y) if 0 <= x <= 1000 and 0 <= y <= 1000 else None


def box_1000(task: Task) -> tuple[int, int, int, int]:
    """Match ScreenSpotv2.evaluate, including outward rounding and closed edges."""
    x, y, w, h = task.bbox
    sx, sy = 1000 / task.width, 1000 / task.height
    return (math.floor(x * sx), math.floor(y * sy),
            min(1000, math.ceil((x + w) * sx)), min(1000, math.ceil((y + h) * sy)))


def score(task: Task, prediction: dict | None) -> dict:
    status = "missing"
    point = None
    if prediction is not None:
        status = prediction.get("status", "ok")
        if status == "ok":
            point = parse_point(prediction["response"])
            status = "invalid"
        elif status not in FAILURES:
            raise ValueError(f"{task.id}: unknown prediction status {status!r}")

    box = box_1000(task)
    pixels = distance = None
    if point is not None:
        u, v = point
        left, top, right, bottom = box
        status = "hit" if left <= u <= right and top <= v <= bottom else "miss"
        pixels = (u * task.width / 1000, v * task.height / 1000)
        x, y, w, h = task.bbox
        distance = math.dist(pixels, (x + w / 2, y + h / 2)) / math.hypot(task.width, task.height)

    area = task.area_fraction
    size = "small" if area < SIZE_CUTS[0] else "medium" if area < SIZE_CUTS[1] else "large"
    return {
        "id": task.id, "screen_id": task.screen_id,
        "platform": task.platform, "data_type": task.data_type,
        "size": size, "area_fraction": area, "bbox_xywh": task.bbox,
        "image_wh": (task.width, task.height), "box_1000": box,
        "point_1000": point, "point_px": pixels, "status": status,
        "normalized_distance": distance,
    }


def evaluate(tasks: list[Task], predictions: Iterable[dict]) -> list[dict]:
    """Join by task ID, retaining the fixed denominator even for incomplete runs."""
    by_id = {}
    expected = {task.id for task in tasks}
    for line, pred in enumerate(predictions, 1):
        if not isinstance(pred, dict) or not isinstance(pred.get("id"), str):
            raise ValueError(f"Prediction {line}: expected an object with a string id")
        key = pred["id"]
        if key not in expected or key in by_id:
            raise ValueError(f"Prediction {line}: unexpected or duplicate ID {key!r}")
        if pred.get("status", "ok") == "ok" and not isinstance(pred.get("response"), str):
            raise ValueError(f"{key}: expected a response string")
        by_id[key] = pred
    return [score(task, by_id.get(task.id)) for task in tasks]


def metrics(rows: list[dict]) -> dict:
    counts = Counter(row["status"] for row in rows)
    distances = [r["normalized_distance"] for r in rows if r["normalized_distance"] is not None]
    return {
        "total": len(rows), "valid_points": len(distances),
        "counts": {s: counts[s] for s in ("hit", "miss", "invalid", "missing", *FAILURES)},
        "hit_rate": counts["hit"] / len(rows),
        "invalid_rate": counts["invalid"] / len(rows),
        "mean_normalized_distance": fmean(distances) if distances else None,
    }


def summarize(rows: list[dict]) -> dict:
    summary = {"overall": metrics(rows)}
    for fields in (("platform",), ("data_type",), ("size",),
                   ("platform", "data_type"), ("size", "data_type")):
        groups = defaultdict(list)
        for row in rows:
            groups["/".join(row[f] for f in fields)].append(row)
        summary["by_" + "_".join(fields)] = {k: metrics(v) for k, v in sorted(groups.items())}
    return summary
