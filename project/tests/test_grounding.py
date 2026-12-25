import hashlib
import json
import math
from dataclasses import replace

import pytest

from src.evaluation.grounding import box_1000, evaluate, parse_point, score, summarize
from src.evaluation.screenspot import Task
from src.models.grounding import SYSTEM_PROMPT, grounding_messages


TASK = Task("desktop-0000", "abc", "test.png", 2000, 500, "desktop", "icon",
            "windows", "open the menu", (101, 10, 100, 18))


def test_official_prompt_and_original_instruction():
    # Exact upstream only_two_action_system_prompt, including its final newline.
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == (
        "f61895fcd0e363a052f901b82a3286c195b46fb5c2a7fbb42bf5818b9db2e753"
    )
    system, user = grounding_messages("  click the button\n")
    assert system == {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}
    assert user["role"] == "user"
    assert user["content"] == [{"type": "image"}, {"type": "text", "text": "  click the button\n"}]


def tool_call(action, point):
    call = {"name": "computer_use", "arguments": {"action": action, "coordinate": point}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


def test_final_complete_action_and_pair_precedence():
    click = tool_call("left_click", [0, 1000])
    move = tool_call("mouse_move", [23, 7])
    assert parse_point(click) == (0, 1000)
    assert parse_point("previous (1,2)\n" + click + move) == (23, 7)
    assert parse_point("first (99,7) then (20, 50) [10, 3]") == (20, 50)
    assert parse_point("first [2, 3] then [ 41,52 ]") == (41, 52)


@pytest.mark.parametrize("text", [
    "", "failure", "click 100 200", "(1, 2) (-1, 9)", "[1001,0]", "[1.5,2]", "[1,2,3]",
    tool_call("scroll", [9, 7]), tool_call("left_click", [True, 20]),
    tool_call("left_click", [11, 22])[:-1], "<tool_call>[10,20]</tool_call>",
    '{"arguments":{"coordinate":[1, 2]}}',
])
def test_invalid_response(text):
    assert parse_point(text) is None


def test_round_outwards_inclusive_on_non_square_image():
    assert box_1000(TASK) == (50, 20, 101, 56)
    for point in ((50, 20), (101, 56)):
        assert score(TASK, {"response": str(point)})["status"] == "hit"
    for point in ((49, 20), (102, 56), (50, 19), (101, 57)):
        assert score(TASK, {"response": str(point)})["status"] == "miss"
    portrait = replace(TASK, width=500, height=2000, bbox=(10, 101, 18, 100))
    assert box_1000(portrait) == (20, 50, 56, 101)
    row = score(portrait, {"response": "[40, 76]"})
    assert row["point_px"] == (20, 152)
    assert row["normalized_distance"] == pytest.approx(math.sqrt(2) / math.hypot(500, 2000))


def test_invalid_response_never_hits_top_left():
    task = replace(TASK, bbox=(0, 0, 20, 20))
    assert score(task, {"response": "(0, 0)"})["status"] == "hit"
    row = score(task, {"response": "no action"})
    assert row["status"] == "invalid" and row["point_px"] is None
    assert summarize([row])["overall"]["mean_normalized_distance"] is None


def test_fixed_denominator_group_metrics_and_size_boundaries():
    tasks = [replace(TASK, id=str(i), bbox=(0, 0, 100, h), data_type=kind)
             for i, (h, kind) in enumerate([(49, "text"), (50, "icon"), (150, "icon"),
                                             (151, "text"), (200, "text")])]
    rows = evaluate(tasks, [
        {"id": "3", "status": "truncated", "response": "(0,0)"},
        {"id": "2", "status": "oom"},
        {"id": "1", "response": "no point"},
        {"id": "0", "response": "(25,49)"},
    ])
    assert [r["status"] for r in rows] == ["hit", "invalid", "oom", "truncated", "missing"]
    summary = summarize(rows)
    assert summary["overall"]["hit_rate"] == summary["overall"]["invalid_rate"] == 0.2
    assert summary["overall"]["mean_normalized_distance"] == 0
    assert summary["by_data_type"]["text"]["total"] == 3
    assert summary["by_size"]["medium"]["total"] == 1
    assert summary["by_size_data_type"]["large/icon"]["total"] == 1
    assert summary["by_platform_data_type"]["desktop/text"]["hit_rate"] == 1 / 3


def test_prediction_schema_and_id_validation():
    pred = {"id": TASK.id, "response": "(1,2)"}
    for batch in ([pred, pred], [dict(pred, id="other")], [dict(pred, status="bad")],
                  [{"id": TASK.id}], [None]):
        with pytest.raises(ValueError):
            evaluate([TASK], batch)
