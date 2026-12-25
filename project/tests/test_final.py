from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.compare_budgets import paired_delta
from scripts.summarize_final import (
    Trial, check_inputs, check_variant, paired_results, timing_sets,
)
from src.models.w4a16 import targets


def test_selected_test_variants_require_graphs_tiles_and_exact_replacements():
    cfg = dict(split="test", decode_mode="graph")
    load = dict(tied_embeddings=True)
    tiles = {"128": {"shape": 1}, "64": {"shape": 2}}
    assert check_variant(cfg, cfg, tiles, load) == "BF16"
    for name, group, scope in (("MLP_G64", 64, "mlp"), ("ALL_G128", 128, "all")):
        quant = dict(group_size=group, scope=scope)
        settings = dict(cfg, quantization=quant, gemv=dict(tiles=tiles[str(group)]))
        weights = dict(load, replaced=targets(scope))
        assert check_variant(settings, cfg, tiles, weights) == name
        with pytest.raises(ValueError, match="projections"):
            check_variant(settings, cfg, tiles, dict(weights, replaced=[]))
        for change in (dict(gemv=None), dict(decode_mode="eager"), dict(split="dev"),
                       dict(quantization=dict(quant, group_size=192))):
            with pytest.raises(ValueError):
                check_variant(dict(settings, **change), cfg, tiles, weights)


def test_identical_inputs_and_first_token_exclusion():
    tasks = [SimpleNamespace(id="first", width=250, height=250)]
    record = dict(id="first", input_wh=[250, 250], resized_wh=[256, 256], visual_tokens=64,
                  prompt_tokens=460, output_tokens=4, status="ok", decode_ms=30, decode_tps=100)
    geometry = {}
    check_inputs(tasks, [record], geometry)
    for change in (dict(id="unknown"), dict(prompt_tokens=461), dict(resized_wh=[256, 288]),
                   dict(decode_tps=4 / 0.03)):
        with pytest.raises(ValueError):
            check_inputs(tasks, [dict(record, **change)], geometry)


def trial(statuses, times, rates):
    rows = [dict(action_ms=ms, decode_tps=tps, output_tokens=35) for ms, tps in zip(times, rates)]
    return Trial({}, rows, {}, [{"status": s} for s in statuses])


def test_common_actions_exclude_one_invalid_pass_and_separate_lengths():
    a = trial(["hit", "miss", "hit"], [10, 12, 11], [100, 90, 95])
    b = deepcopy(a)
    b.scores[0]["status"] = "invalid"
    b.records[1]["output_tokens"] = 36
    runs = {"a": [a, a], "b": [a, b], "c": [a, a]}
    assert timing_sets(runs) == ([1, 2], [2])
    b.records[1]["decode_tps"] = b.records[2]["decode_tps"] = None
    with pytest.raises(ValueError, match="No common"):
        timing_sets(runs)


def test_bootstrap_retains_failed_answers_in_quality_and_resamples_whole_screens():
    tasks = [SimpleNamespace(screen_id=s) for s in ("A", "A", "B", "C")]
    a = trial(["hit", "miss", "hit", "hit"], [8, 12, 9, 100], [100, 80, 70, 50])
    b = trial(["miss", "hit", "hit", "invalid"], [4, 6, 4.5, 1], [200, 160, 140, 500])
    second = deepcopy(b)
    second.scores[1]["status"] = "miss"
    second.records[1]["action_ms"] = 9
    runs = {"BF16": [a, a], "quantized": [b, second]}
    common, _ = timing_sets(runs)
    row, = paired_results(tasks, runs, common, samples=200)
    assert (row["lost"], row["gained"], row["hit_pp"]) == (2, 1, -25)
    assert row["decode_speedup"] == row["decode_speedup_low"] == row["decode_speedup_high"] == 2
    assert row["decode_tps"] == 80 and row["action_speedup"] == 2

    def series(trials):
        return [{i: (int(s["status"] == "hit"), t.records[i]["action_ms"])
                 for i, s in enumerate(t.scores)} for t in trials]

    ref = paired_delta([[0, 1], [2], [3]], series([a, a]), series([b, second]),
                       samples=200, timed_ids=set(common))
    for k, value in ref.items():
        assert row[k] == pytest.approx(value)
