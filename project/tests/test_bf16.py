from types import SimpleNamespace

import pytest
import torch

from scripts.analyze_profile import amdahl, breakdown, match_kernels
from src.evaluation.screenspot import Task
from src.profiling.inference import FirstToken, RequestTimer, finish
from src.profiling.summary import MEASURES, aggregate


def test_eos_required_even_for_complete_point():
    assert finish("[123, 456]", [1, 7], [7, 8])["point"] == (123, 456)
    assert finish("[123, 456]", [1, 8], [7, 8])["status"] == "ok"
    result = finish("[123, 456]", [1, 2], [7, 8])
    assert result["status"] == "truncated" and result["point"] is None


def test_first_token_only_observes_once():
    calls = []
    marker = FirstToken(SimpleNamespace(record=lambda: calls.append("record"),
                                        synchronize=lambda: calls.append("sync")))
    for _ in range(3):
        assert marker(None, None) is False
    assert calls == ["record", "sync"] and marker.ready is not None


def test_timing_excludes_vision_from_prefill_and_first_token_from_decode(monkeypatch):
    # Simulate the order of generate() and reproduce event timestamps in ms.
    clock = [0]

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.time = clock[0]

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.time - self.time

    class Layer(torch.nn.Module):
        def forward(self, millis):
            clock[0] += millis

    class Model:
        model = SimpleNamespace(visual=Layer(), language_model=Layer())

        def generate(self, stopping_criteria, **kwargs):
            self.model.visual(30)
            for ms in (20, 5, 5):
                self.model.language_model(ms)
                stopping_criteria[0](None, None)
            return torch.tensor([[77, 11, 12, 7]])

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr("src.profiling.inference.perf_counter", lambda: clock[0] / 1000)
    monkeypatch.setattr("src.profiling.inference.prepare", lambda *_: ({}, {"prompt_tokens": 1}))
    processor = SimpleNamespace(decode=lambda tokens, **kw: str(tokens[:-1]))
    timer = RequestTimer(Model(), processor, SimpleNamespace(eos_token_id=7))
    for _ in range(2):
        row = timer.measure(None, "click", 1024)
        assert row["vision_ms"] == 30 and row["prefill_ms"] == 20
        assert row["ttft_ms"] == pytest.approx(50)
        assert row["decode_ms"] == 10 and row["decode_tps"] == 200
        assert row["action_ms"] == pytest.approx(60) and row["point"] == (11, 12)


def test_repeats_and_coverage():
    tasks = [Task(f"web-{i:04}", "same", "i.png", 100, 100, "web", "text", "site", "x",
                  (0, 0, 10, 10)) for i in range(3)]
    good = dict.fromkeys(MEASURES, 10) | dict(id=tasks[0].id, status="ok", response="[20, 20]")
    bad = dict(id=tasks[1].id, status="ok", response="invalid")
    oom = dict(id=tasks[2].id, status="oom")
    changed = dict(good, response="[990, 990]", action_ms=30)
    out = aggregate(tasks, [[good, bad, oom], [changed, bad, oom]])
    assert out["quality"]["overall"]["hit_rate"] == 1 / 3
    assert out["overall_by_pass"][1]["hit_rate"] == 0
    assert out["changed_ids"] == [good["id"]]
    assert (out["timed_actions"], out["expected_requests"]) == (2, 6)
    assert out["timing"]["action_ms"]["median"] == 20
    assert out["timing"]["action_ms"]["p95"] == pytest.approx(29)


def test_profile_uses_cuda_durations_and_excludes_gaps():
    tagged = [
        dict(signature="a", category="kernel", phase="first_forward", component="attention"),
        dict(signature="b", category="kernel", phase="decode", component="mlp"),
        dict(signature="c", category="gpu_memcpy", phase="decode", component="mlp"),
    ]
    cuda = [dict(e, ts=i * 2_000_000, dur=1_000_000) for i, e in enumerate(tagged)]
    labels = match_kernels([tagged[-1], *tagged], cuda)
    stats = breakdown(labels, cuda)
    assert stats["phase_ms"]["decode"] == {"mlp": 1}
    assert stats["phase_ms"]["transfers"] == {"memory": 1}
    assert stats["gpu_busy_ms"] == 3 and stats["internal_gaps_ms"] == 2
    assert amdahl(stats, 5)["speedup_2x"] == pytest.approx(1.25)
    with pytest.raises(ValueError, match="signature"):
        match_kernels(tagged, [cuda[1], cuda[0], cuda[2]])
    with pytest.raises(ValueError, match="Overlapping"):
        breakdown(labels, [cuda[0], dict(cuda[1], ts=99), cuda[2]])


def test_paired_delta_keeps_screenshots_together():
    from scripts.compare_budgets import paired_delta

    groups = [["x", "y"], ["z"]]
    ref = [{"x": (0, 10), "y": (1, 20), "z": (1, 30)}]
    new = [{"x": (1, 15), "y": (0, 25), "z": (1, 35)}]
    result = paired_delta(groups, ref, new, samples=100)
    assert result["hit_pp"] == result["hit_pp_low"] == result["hit_pp_high"] == 0
    assert result["action_ms"] == result["action_ms_low"] == result["action_ms_high"] == 5
