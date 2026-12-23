"""Tests for the chapter 3 Workbench (Volume III)."""
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb3_3_a_curation_collapse", "wb3_3_b_preferences", "lab_answer_wb3_3"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_template_normalization():
    import wb3_3_a_curation_collapse as a
    assert a.norm("Please refund order 8892.") == a.norm("please refund order 17") == "please refund order #"


def test_closed_form_policy_beats_neighbours():
    """pi_ref exp(r/beta)/Z maximizes E[r] - beta KL on random problems (independent generator)."""
    rs = np.random.default_rng(7)
    for _ in range(20):
        q = rs.dirichlet(np.ones(6))
        r = rs.normal(size=6)
        beta = rs.uniform(0.1, 2)
        J = lambda p: p @ r - beta * np.sum(p * np.log(p / q))
        star = q * np.exp(r / beta)
        star /= star.sum()
        for _ in range(50):
            other = np.abs(star + rs.normal(scale=0.01, size=6))
            other /= other.sum()
            assert J(star) >= J(other) - 1e-12


def test_dpo_equals_kl_optimum():
    import wb3_3_b_preferences as b
    assert np.max(np.abs(b.pi_dpo - b.pi_rlhf)) < 1e-7


def test_true_reward_peaks_then_falls():
    import wb3_3_b_preferences as b
    tr = b.rows[:, 3]
    i = int(np.argmax(tr))
    assert 0 < i < len(tr) - 1 and tr[-1] < tr[0] < tr[i]
    assert np.all(np.diff(b.rows[:, 2]) > -1e-9)      # proxy keeps rising as beta falls
