import json
import sys
import tomllib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from scripts import evaluate_screenspot, prepare_screenspot
from src.evaluation.grounding import score
from src.evaluation.screenspot import DATA, PLATFORM_COUNTS, ROOT, SPLITS, load_tasks
from src.models.grounding import grounding_inputs


def test_offline_missing_and_corrupt_sources(tmp_path):
    with pytest.raises(FileNotFoundError, match="offline"):
        prepare_screenspot.fetch(tmp_path, offline=True)
    (tmp_path / "screenspot_desktop_v2.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_screenspot.fetch(tmp_path, offline=True)


def test_index_groups_by_pixels_and_preserves_originals(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    with ZipFile(raw / prepare_screenspot.ARCHIVE, "w") as archive:
        for i, color in enumerate(("red", "red", "blue", "green")):
            name = f"{i}.png"
            data = BytesIO()
            Image.new("RGB", (40, 30), color).save(data, format="PNG", compress_level=i)
            archive.writestr(f"screenspotv2_image/{name}", data.getvalue())
            rows.append({"img_filename": name, "bbox": [5, 7, 20, 10], "data_type": "text",
                         "data_source": "test", "instruction": "click here "})
        archive.writestr("screenspotv2_image/unused.tar", b"ignored")
    for platform in PLATFORM_COUNTS:
        annotations = rows if platform == "desktop" else []
        (raw / f"screenspot_{platform}_v2.json").write_text(json.dumps(annotations))
    tasks = prepare_screenspot.index_tasks(tmp_path)
    assert tasks[0].screen_id == tasks[1].screen_id != tasks[2].screen_id
    assert tasks[0].image_path(tmp_path).read_bytes() != tasks[1].image_path(tmp_path).read_bytes()
    assert tasks[0].instruction == "click here " and tasks[0].bbox == (5, 7, 20, 10)
    assert len(list((tmp_path / "images").iterdir())) == 4
    selected = prepare_screenspot.sample_groups(tasks, 2, seed=2026)
    assert len(selected) == 2 and (tasks[0] in selected) == (tasks[1] in selected)
    assert selected == prepare_screenspot.sample_groups(tasks, 2, seed=2026)
    with pytest.raises(ValueError, match="whole screenshots"):
        prepare_screenspot.sample_groups(tasks[:2], 1, seed=2026)


def test_fixed_ids():
    splits = json.loads(SPLITS.read_bytes())
    assert len(set(splits["smoke"])) == len(splits["smoke"]) == 20
    assert len(set(splits["dev"])) == len(splits["dev"]) == 150
    assert set(splits["smoke"]) < set(splits["dev"])


prepared = pytest.mark.skipif(not (DATA / "tasks.json").exists(), reason="prepare ScreenSpot-V2 first")


@prepared
def test_real_split_integrity_and_all_centers():
    full = load_tasks("full")
    assert prepare_screenspot.make_splits(full) == json.loads(SPLITS.read_bytes())
    assert len({t.img_filename for t in full}) == 730
    assert len({t.screen_id for t in full}) == 727
    dev, test, smoke = load_tasks("dev"), load_tasks("test"), load_tasks("smoke")
    assert set(smoke) < set(dev) and set(dev) | set(test) == set(full)
    assert not {t.screen_id for t in dev} & {t.screen_id for t in test}
    assert not {t.screen_id for t in smoke} & {t.screen_id for t in set(dev) - set(smoke)}
    for split in (smoke, dev, test):
        assert len({(t.platform, t.data_type) for t in split}) == 6
    for task in full:
        x, y, w, h = task.bbox
        u = round((x + w / 2) * 1000 / task.width)
        v = round((y + h / 2) * 1000 / task.height)
        row = score(task, {"response": str([u, v])})
        assert row["status"] == "hit" and row["normalized_distance"] <= 0.0005 + 1e-12
        assert all(0 <= n <= 1000 for n in row["box_1000"])


@prepared
def test_offline_smoke_cli(tmp_path, monkeypatch):
    fixture = ROOT / "tests/fixtures/screenspot_smoke.jsonl"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--split", "smoke", "--predictions", str(fixture),
                                      "--output-dir", str(tmp_path), "--overlays", "desktop-0123"])
    evaluate_screenspot.main()
    out, = tmp_path.iterdir()
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["dev_overlap"] == 20 and summary["screenshots"] == 13
    assert summary["overall"]["counts"] == {
        "hit": 8, "miss": 6, "invalid": 2, "error": 1, "oom": 1, "missing": 1, "truncated": 1,
    }
    assert len((out / "scores.jsonl").read_text().splitlines()) == 20
    with Image.open(out / "desktop-0123-hit.png") as overlay:
        assert overlay.size == (839, 638)
        assert overlay.getpixel((161, 78)) == (34, 237, 104)


@prepared
def test_smoke_with_cached_processor():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoProcessor

    config = tomllib.loads((ROOT / "configs/gui_owl_2b.toml").read_text())
    model = config["model"]
    cached = try_to_load_from_cache(model["id"], "tokenizer.json", revision=model["revision"])
    if not isinstance(cached, str):
        pytest.skip("Run scripts.check_env first to cache the GUI-Owl processor")
    processor = AutoProcessor.from_pretrained(Path(cached).parent, local_files_only=True, use_fast=True)
    budget = config["inference"]["max_visual_tokens"]
    image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    for task in load_tasks("smoke"):
        with Image.open(task.image_path()) as image:
            inputs = grounding_inputs(processor, image, task.instruction, budget)
        expected = int(inputs.image_grid_thw.prod()) // processor.image_processor.merge_size**2
        assert inputs.input_ids.shape[0] == len(inputs.image_grid_thw) == 1
        assert 0 < int((inputs.input_ids == image_id).sum()) == expected <= budget
