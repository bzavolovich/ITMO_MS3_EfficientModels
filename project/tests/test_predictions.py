from types import SimpleNamespace

import pytest

from scripts.plot_predictions import EXAMPLES, Example, View, annotations, select, views
from scripts.summarize_final import VARIANTS, Trial


def test_detail_reuses_source_coordinates_without_changing_aspect_ratio():
    task = SimpleNamespace(id="maps", width=2880, height=1800, bbox=(553, 1688, 88, 81))
    overview, detail = views(task, (468, 1658, 256))
    assert overview.bounds == pytest.approx((0, 0, 2880, 1800))
    assert detail.point(468, 1658) == (detail.x, detail.y)
    assert detail.point(724, 1658) == (detail.x + detail.w, detail.y)
    x, y, w, h = detail.box(*task.bbox)
    assert w / h == pytest.approx(88 / 81)
    assert detail.point(597, 1728.5) == pytest.approx((x + w / 2, y + h / 2))
    with pytest.raises(ValueError, match="extends beyond"):
        views(task, (468, 1700, 256))


def test_overlapping_or_offscreen_clicks_are_not_moved_to_fit():
    v = View(0, 0, 500, 300, 1)
    task = SimpleNamespace(id="a", bbox=(50, 100, 90, 40))
    scores = [dict(point_px=(x, 120)) for x in (100, 200, 300)]
    assert len(annotations(v, task, scores)) == 4
    for x in (101, 498):
        scores[1]["point_px"] = x, 120
        with pytest.raises(ValueError, match="Clipped or overlapping"):
            annotations(v, task, scores)


def test_one_case_per_pattern_and_no_fabricated_points_for_invalid_responses():
    assert {e.hits for e in EXAMPLES} == {f"{i:03b}" for i in range(8)}
    tasks = [SimpleNamespace(id=i, bbox=(10, 10, 40, 40)) for i in ("a", "b", "c")]
    example = Example("a", "101", "", "", (0, 0, 100))
    runs = {}
    for name in VARIANTS:
        miss = name == "ALL_G128"
        score = dict(status="miss" if miss else "hit", point_px=(80 if miss else 20, 20))
        records = [dict(decode_tps=100, output_tokens=35, response='{"action":"left_click"}')] * 3
        scores = [score, score, dict(status="invalid", point_px=None) if miss else score]
        trial = Trial({}, records, {}, scores)
        runs[name] = [trial, trial]
    row, = select(tasks, runs, [example])
    assert row[-2:] == (2, 2)
    runs["BF16"][0].scores[0]["point_px"] = (50.5, 20)
    with pytest.raises(ValueError, match="Rounding-sensitive"):
        list(select(tasks, runs, [example]))
