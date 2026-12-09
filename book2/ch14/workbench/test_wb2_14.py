"""Tests for the chapter 14 Workbench (Volume II). The judge and the new prompt are replayed from expected/recorded."""
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

import make_eval14 as me
import wb2_14_a_judge as ja
import wb2_14_b_gate as gb
import wb2_14_c_traj_contam as tc

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["make_eval14", "wb2_14_a_judge", "wb2_14_b_gate", "wb2_14_c_traj_contam", "export14"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_recorded_runs_match_their_checksums():
    rec = HERE / "expected" / "recorded"
    for name, digest in json.loads((rec / "SHA256SUMS.json").read_text(encoding="utf-8")).items():
        assert hashlib.sha256((rec / name).read_bytes()).hexdigest() == digest, name


def test_wrong_values_differ_and_keep_their_form():
    assert me.wrong_value("30 days", []) == "60 days"
    assert me.wrong_value("7.50 euros", []) == "15.00 euros"
    assert me.wrong_value("21:00", []) == "18:00"
    assert me.wrong_value("out of stock", ["bank declined", "out of stock"]) == "bank declined"


def test_kappa_and_sign_test():
    assert ja.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(ja.kappa([1, 0, 1, 0], [0, 1, 0, 1]) + 1.0) < 1e-12
    assert ja.sign_test(18, 36) == 1.0
    assert ja.sign_test(0, 10) == 2 / 1024


def test_gate_rule():
    assert gb.decide(-0.01, 0.2) == "PASS" and gb.decide(-0.3, -0.01) == "FAIL" and gb.decide(-0.2, 0.1) == "HOLD"


def test_ngram_detector():
    assert tc.grams("one two three four five six seven eight") == {"one two three four five six seven eight"}
    assert tc.grams("too short to share") == set()
