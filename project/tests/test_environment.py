import json
import tomllib

import pytest
import torch

from scripts.check_env import ROOT, check_gpu
from src.models.processor import image_size_limits
from src.profiling.run import Run


def test_locked_model_revision():
    with (ROOT / "configs/gui_owl_2b.toml").open("rb") as file:
        config = tomllib.load(file)
    revision = config["model"]["revision"]
    assert len(revision) == 40 and int(revision, 16)
    assert config["inference"]["batch_size"] == 1


def test_missing_cuda_fails_explicitly(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        check_gpu({})


def test_full_hd_token_limit():
    from PIL import Image
    from transformers import Qwen2VLImageProcessorFast

    processor = Qwen2VLImageProcessorFast(
        patch_size=16, merge_size=2,
        size={"shortest_edge": 65536, "longest_edge": 16777216},
    )
    limits = image_size_limits(processor, 1024)
    pixels = Image.new("RGB", (1920, 1080))
    inputs = processor(images=[pixels], size=limits, return_tensors="pt")
    assert int(inputs.image_grid_thw.prod()) // processor.merge_size**2 == 1008
    assert processor.size["longest_edge"] == 16777216
    with pytest.raises(ValueError, match="below the processor minimum"):
        image_size_limits(processor, 32)


def test_separate_peaks_and_oom(tmp_path, monkeypatch):
    # Exercise reporting on Mac without trying to allocate device memory.
    resets = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(1))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 20)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 100 * len(resets))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 256)

    run = Run(tmp_path, {"batch_size": 1})
    with run.phase("load", cuda=True) as metrics:
        metrics["layers"] = 28
    with pytest.raises(torch.cuda.OutOfMemoryError):
        with run.phase("quantize", cuda=True):
            raise torch.cuda.OutOfMemoryError("test")

    data = json.loads(run.path.read_text())
    assert data["config"]["batch_size"] == 1
    assert data["status"] == "oom" and data["failed_phase"] == "quantize"
    load, quantize = data["phases"]
    assert load["status"] == "ok" and load["metrics"]["layers"] == 28
    assert load["peak_allocated_bytes"] == 100
    assert quantize["peak_allocated_bytes"] == 200
    assert quantize["peak_reserved_bytes"] == 256


def test_non_memory_failure(tmp_path):
    run = Run(tmp_path, {})
    with pytest.raises(ValueError):
        with run.phase("processor"):
            raise ValueError("invalid input")
    assert json.loads(run.path.read_text())["status"] == "error"
