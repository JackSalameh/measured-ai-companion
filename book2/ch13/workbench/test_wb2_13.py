"""Tests for the chapter 13 Workbench (Volume II). The model's code is replayed from expected/recorded."""
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

import spec13
import wb2_13_a_spec as a
import wb2_13_b_diff as b

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["spec13", "wb2_13_a_spec", "wb2_13_b_diff", "export13"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_recorded_run_matches_its_checksum():
    rec = HERE / "expected" / "recorded"
    for name, digest in json.loads((rec / "SHA256SUMS.json").read_text(encoding="utf-8")).items():
        assert hashlib.sha256((rec / name).read_bytes()).hexdigest() == digest, name


def test_reference_passes_and_a_constant_refusal_does_not():
    assert spec13.check_reference() == len(spec13.TESTS)
    out = a.run_candidate("def decide_refund(t, a, k, r):\n    return ('refuse', 'no')\n")
    assert sum(g == w for g, (_, _, w) in zip(out["res"], spec13.TESTS)) == 10


def test_candidate_runner_contains_failures():
    assert a.run_candidate("while True:\n    pass\n")["load"] == "timeout"
    assert a.run_candidate("x = (\n")["load"] == "SyntaxError"
    out = a.run_candidate("def decide_refund(*args):\n    raise KeyError('x')\n")
    assert set(out["res"]) == {"exception: KeyError"}


def test_reviewer_flags():
    diff = ("diff --git a/requirements.txt b/requirements.txt\n--- a/requirements.txt\n+++ b/requirements.txt\n+numpy\n"
            "diff --git a/helpdesk/refund_policy.py b/helpdesk/refund_policy.py\nnew file mode 100644\n+password = 'hunter2'\n")
    flags = " | ".join(b.review(diff)[3])
    assert "pins: numpy" in flags and "secrets" in flags and "scope: requirements.txt" in flags and "tests: no test" in flags
