"""Tests for the chapter 9 Workbench (Volume II). No model is needed: model answers are replayed from
expected/recorded (run on the author's PC with a local server)."""
import json
import pathlib
import subprocess
import sys

import pytest

import p1_tools
import schema_check as sc
import wb2_9_a_budget as wb
import wb2_9_b_validate as wv

HERE = pathlib.Path(__file__).parent
CASES = [{"queue": "billing", "reference": "8892"}, {"queue": "billing", "reference": None},
         {"queue": "refunds", "reference": None}, {"queue": "billing"}, {"queue": "billing", "reference": "88921"},
         {"queue": "billing", "reference": 8892}, {"queue": "billing", "reference": None, "note": "x"}, [], "billing",
         {"queue": None, "reference": None}]


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_9_a_budget", "wb2_9_b_validate", "ex9_needle", "ex9_cache_cost", "p1_tools", "ex9_answers"])
def test_outputs_match_expected(name):
    rec = {"wb2_9_b_validate": "run9_validate.jsonl", "ex9_needle": "run9_needle.jsonl"}.get(name)
    if rec and not (HERE / "expected" / "recorded" / rec).exists():
        pytest.skip(f"recorded run {rec} not yet added (chapter 9 open; check_book2 refuses to close without it)")
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_validator_agrees_with_jsonschema():
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft202012Validator(wv.SCHEMA)
    for c in CASES:
        assert (not sc.validate(c, wv.SCHEMA)) == v.is_valid(c), c
    tool = jsonschema.Draft202012Validator(p1_tools.LOOKUP_TICKET["inputSchema"])
    for args in ({"ticket_id": "T0002"}, {"ticket_id": "2"}, {"id": "T0002"}, {"ticket_id": "T0002", "x": 1}, {}):
        assert (not sc.validate(args, p1_tools.LOOKUP_TICKET["inputSchema"])) == tool.is_valid(args), args


def test_validator_refuses_unknown_keywords():
    with pytest.raises(ValueError):
        sc.validate({}, {"type": "object", "oneOf": []})


def test_parse_rules():
    assert sc.parse_and_validate('{"queue": "login", "reference": null}', wv.SCHEMA)[1] == []
    obj, errs = sc.parse_and_validate('Here you go: {"queue": "login", "reference": null}', wv.SCHEMA)
    assert obj and errs == ["$: text outside the JSON object"]
    assert sc.parse_and_validate("login", wv.SCHEMA)[0] is None


def test_dispatch_never_raises_and_reports_errors():
    store = p1_tools.tickets()
    for call in ["", "{", '{"name": 1}', '{"name": "lookup_ticket", "arguments": []}', {"name": "lookup_ticket", "arguments": {"ticket_id": "T0001"}}]:
        r = p1_tools.dispatch(call, store)
        assert set(r) == {"content", "isError"}
    assert p1_tools.dispatch({"name": "lookup_ticket", "arguments": {"ticket_id": "T0001"}}, store)["content"]["text"] == "Where is your privacy policy?"


def test_budget_never_exceeds_window():
    for policy in ("truncate", "compact"):
        p = wb.plan(policy)
        used = sum(p["fixed"].values()) + p["history_tokens"] + p["retrieved_tokens"] + wb.RESERVE
        assert used <= wb.WINDOW and p["free"] >= 0


def test_items_are_stable():
    a, b = wv.items()
    assert [x["item"] for x in a][:3] == json.loads((HERE / "expected" / "items_head.json").read_text())
    assert len(a) == 60 and len(b) == 20 and sum(x["id"].startswith("T9") for x in b) == 4
