"""Tests for the chapter 5 Workbench (Volume III)."""
import math
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import reason5 as rs  # noqa: E402
import wb3_5_a_voting as a  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb3_5_a_voting", "wb3_5_b_budget", "lab_answer_wb3_5"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_majority_identity():
    for p in (0.2, 0.5, 0.7):
        assert abs(a.maj_binary(p, 3) - (p ** 3 + 3 * p * p * (1 - p))) < 1e-15


def test_plurality_matches_binary_with_one_wrong_value():
    for n in (1, 3, 5, 7):
        assert abs(a.plurality(0.4, n, 1) - a.maj_binary(0.4, n)) < 1e-12


def test_passk_estimator_edges():
    assert a.pass_unbiased(10, 0, 3) == 0.0
    assert a.pass_unbiased(10, 8, 3) == 1.0
    assert abs(a.pass_unbiased(10, 3, 3) - (1 - math.comb(7, 3) / math.comb(10, 3))) < 1e-15


def test_verifier():
    good = "Total = 8 boxes * 25 pens/box = 200 pens. Left = 200 - 72 = 128.\nAnswer: 128"
    bad_arith = "8 * 25 = 210\n210 - 72 = 138\nAnswer: 138"
    mismatch = "8 * 25 = 200\n200 - 72 = 128\nAnswer: 129"
    assert rs.verify(good) and not rs.verify(bad_arith) and not rs.verify(mismatch)
    assert rs.answer("so **Answer:** 1,024 items") == 1024


def test_pattern_is_fast_on_long_text():
    import time
    t = time.time()
    rs.equations("pages " * 3000 + "1 + 1 = 2")
    assert time.time() - t < 1.0
