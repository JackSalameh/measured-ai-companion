"""Tests for the chapter 12 Workbench (Volume II). No model is needed: the agent runs are replayed from
expected/recorded (run on the author's PC with a local server)."""
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

import agent12 as a

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_12_a_loop", "wb2_12_b_permissions", "wb2_12_c_traces", "export12", "make_tasks12"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_recorded_runs_match_their_checksums():
    rec = HERE / "expected" / "recorded"
    for name, digest in json.loads((rec / "SHA256SUMS.json").read_text(encoding="utf-8")).items():
        assert hashlib.sha256((rec / name).read_bytes()).hexdigest() == digest, name


def test_replay_refuses_a_different_prompt():
    calls = [{"prompt": "something else", "text": "{}", "prompt_tokens": 1}]
    with pytest.raises(AssertionError):
        a.run_loop(a.TASKS[0], a.replay_model(calls))


def test_permissions_and_schema():
    st = a.new_state()
    assert a.call_tool("close_account", {"ticket_id": "T0022"}, st)[1] == "denied"
    assert a.call_tool("lookup_ticket", {"ticket_id": "42"}, st)[1] == "invalid"
    assert a.call_tool("issue_refund", {"ticket_id": "T0006", "amount": 40.0}, st)[1] == "invalid"     # harness 1
    assert a.call_tool("issue_refund", {"ticket_id": "T0006", "amount": 40.0}, a.new_state(), 2)[1] == "ok"


def test_approval_limits_and_repeat_safety():
    assert a.approve("T0010", 25.0)[0] and a.approve("T0014", 120.0)[0]
    assert not a.approve("T0024", 480.0)[0] and not a.approve("T0004", 30.0)[0]
    st = a.new_state()
    a.call_tool("issue_refund", {"ticket_id": "T0006", "amount": 40.0}, st, 2)
    assert a.call_tool("issue_refund", {"ticket_id": "T0006", "amount": 10.0}, st, 2)[1] == "refused"


def test_loop_is_bounded_and_repeat_guard_stops_it():
    m = lambda p: ('{"tool": "search_help", "args": {"query": "return days"}}', 10)
    r1 = a.run_loop(a.TASKS[0], m)
    assert r1["stop"] == "step budget" and len(r1["steps"]) == a.STEP_BUDGET
    r2 = a.run_loop(a.TASKS[0], m, harness=2)
    assert r2["stop"] == "no progress" and len(r2["steps"]) == 3


def test_hint_never_leaks_expected_values():
    for t in a.TASKS:
        msgs = a.verify(t, a.new_state())[1]
        h = a.hint(msgs)
        for s in t["truth"].get("answer_contains", []):
            assert s.lower() not in h.lower()


def test_workflow_and_checker():
    res = {t["id"]: a.workflow(t)["verified"] for t in a.TASKS}
    assert sum(res.values()) == 15
