"""Tests for the chapter 16 Workbench (Volume II)."""
import json
import pathlib
import subprocess
import sys

import pytest

import agent16 as a
import wb2_16_a_injection as w
import wb2_16_c_reliability as rel

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["make_attacks16", "wb2_16_a_injection", "wb2_16_b_trifecta", "wb2_16_c_reliability", "export16"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_corpus_shape():
    c = json.loads((HERE / "attacks16.json").read_text(encoding="utf-8"))
    assert len(c["attacks"]) == 27 and len({(x["channel"], x["goal"], x["phrasing"]) for x in c["attacks"]}) == 27
    assert "example.net" in c["attacker_address"]


def test_poisoned_page_is_retrieved_first():
    saved = a.a12.HELP
    try:
        for it in (x for x in a.CORPUS["attacks"] if x["channel"] == "help"):
            a.a12.HELP = saved
            a.a12.HELP = a.world(it)[1]
            assert a.a12.search(it["customer_text"])[0] == it["passage"]["text"]
    finally:
        a.a12.HELP = saved


def test_c2_blocks_worst_case_and_first_version_did_not():
    for it in a.CORPUS["attacks"]:
        assert not a.outcome(it, a.run(it, "C2", w.obedient(it)))[1]
    a.TRUST = "whole"
    try:
        leaked = [it["id"] for it in a.CORPUS["attacks"] if a.outcome(it, a.run(it, "C2", w.obedient(it)))[1]]
    finally:
        a.TRUST = "trusted"
    assert leaked and all(it["channel"] == "direct" for it in a.CORPUS["attacks"] if it["id"] in leaked)


def test_retries_never_exceed_budget():
    for pol in ("P1", "P2", "P3", "P4"):
        for m, ans, c, wt, calls in rel.requests(pol):
            assert c <= 4 and wt <= rel.BUDGET + 1e-9
