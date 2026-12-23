"""Tests for chapter 18 (Volume III)."""
import copy
import pathlib
import subprocess
import sys

import review18 as rv
import wb3_18_a_portfolio_runner as pr

H = pathlib.Path(__file__).resolve().parent
CHK = rv.load("design_checklist.json")


def test_parse_counts():
    assert pr.parse_counts("....\n12 passed, 1 skipped in 3.20s\n") == {"passed": 12, "skipped": 1}
    assert pr.parse_counts("F.\n1 failed, 1 passed in 0.1s") == {"failed": 1, "passed": 1}
    assert pr.parse_counts("ERROR x\n1 error in 0.1s") == {"error": 1}
    assert pr.parse_counts("") == {}


def test_a_crash_or_missing_pytest_is_a_failure():
    assert pr.judge_run(0, "3 passed in 1s") == {"passed": 3}
    assert pr.judge_run(1, "") == {"error": 1}
    assert pr.judge_run(2, "1 passed in 0.1s") == {"passed": 1, "error": 1}
    assert pr.judge_run(1, "1 failed, 2 passed in 0.1s") == {"failed": 1, "passed": 2}


def test_runner_finds_every_volume_and_skips_itself():
    for v, n in ((1, 16), (2, 17), (3, 17)):
        chapters = {ch for ch, _ in pr.test_dirs(v) if len(ch) == 4}
        assert len(chapters) >= n - 1, (v, sorted(chapters))
    assert all(d != H for v in (1, 2, 3) for _, d in pr.test_dirs(v))


def test_rules_pass_fail_missing():
    full = {"a": {"x": 1, "t": True, "n": 5, "m": 3, "l": [{"owner": "o"}]}}
    it = lambda rule: {"rule": rule}
    assert rv.judge(it(["present", "a.x"]), full) == "pass"
    assert rv.judge(it(["present", "a.zz"]), full) == "missing"
    assert rv.judge(it(["true", "a.x"]), full) == "fail"            # 1 is not True
    assert rv.judge(it(["all_true", ["a.t"], "and_at_least", "a.n", "a.m"]), full) == "pass"
    assert rv.judge(it(["all_true", ["a.t"], "and_at_least", "a.m", "a.n"]), full) == "fail"
    assert rv.judge(it(["nonempty_with", "a.l", "owner"]), full) == "pass"
    bad = copy.deepcopy(full)
    bad["a"]["l"].append({"owner": ""})
    assert rv.judge(it(["nonempty_with", "a.l", "owner"]), bad) == "fail"
    assert rv.judge(it(["all_present", ["a.x", "a.q"]]), full) == "missing"


def test_verdict_rules():
    allpass = {"name": "x"}
    rows, score, major, verdict = rv.review({"items": []}, allpass)
    assert verdict == "approve"
    one_major = {"items": [{"id": "M", "severity": "major", "rule": ["true", "a"], "question": "", "source": ""}]}
    assert rv.review(one_major, {"a": False})[3] == "do not approve yet"
    minors = {"items": [{"id": f"m{i}", "severity": "minor", "rule": ["true", "a"], "question": "", "source": ""} for i in range(5)]}
    assert rv.review(minors, {"a": False})[3] == "approve with conditions"
    for passed, want in ((15, "approve with conditions"), (16, "approve")):    # the 80% boundary on 20 items
        items = [{"id": f"p{i}", "severity": "minor", "rule": ["true", "y" if i < passed else "a"]} for i in range(20)]
        assert rv.review({"items": items}, {"a": False, "y": True})[3] == want


def test_checklist_ids_unique_and_complete():
    ids = [i["id"] for i in CHK["items"]]
    assert ids == [f"C{k:02d}" for k in range(1, 21)]
    assert all(i["severity"] in ("major", "minor") for i in CHK["items"])


def test_outputs_match_expected():
    for script, exp in (("wb3_18_b_design_review.py", "wb3_18_b.txt"), ("lab_answer_wb3_18.py", "lab_wb3_18.txt")):
        out = subprocess.run([sys.executable, script], cwd=H, capture_output=True, text=True, check=True).stdout
        assert out == (H / "expected" / exp).read_text()


def test_matlab_scores_the_same():
    """G5: b3ch18_matlab_check.m scored both designs independently; every item and both scores agree."""
    import json
    lines = (H / "expected" / "matlab_ch18.txt").read_text().split("\n")
    m = {}
    for line in lines:
        p = line.split()
        if len(p) == 3:
            m[(p[0], p[1])] = p[2]
    reg = json.loads((H.parents[1] / "ch14" / "workbench" / "p1_register.json").read_text())["risks"]
    p1 = rv.load("p1_design18.json")
    p1["governance"]["risks"] = reg
    for n, design in (("1", rv.load("sample_design18.json")), ("2", p1)):
        rows, score, major, _ = rv.review(CHK, design)
        for it, res in rows:
            assert m[(n, it["id"])] == res, (n, it["id"])
        assert f"{n} score {score} major_open {len(major)}" in lines
