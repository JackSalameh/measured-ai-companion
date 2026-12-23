"""Tests for the chapter 1 Workbench (Volume III)."""
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import scalekit as sk

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb3_1_a_scaling_sweep", "wb3_1_b_compute_planner", "lab_answer_wb3_1"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_source_is_a_distribution_and_floor_below_uniform():
    pi, P = sk.make_source()
    assert abs(pi.sum() - 1) < 1e-12 and np.allclose(P.sum(axis=1), 1)
    assert 0 < sk.entropy_floor(pi, P) < math.log(sk.V)


def test_true_model_reaches_the_floor_exactly():
    pi, P = sk.make_source()
    assert abs(sk.expected_loss(pi, P, np.log(P)) - sk.entropy_floor(pi, P)) < 1e-12


def test_counts_sum_to_n():
    pi, P = sk.make_source()
    assert sk.sample_counts(pi, P, 1000, sk.Rng(1)).sum() == 1000


def test_fit_recovers_a_known_law():
    N = np.repeat([1e3, 3e3, 1e4, 3e4, 1e5], 5)
    D = np.tile([1e4, 1e5, 1e6, 1e7, 1e8], 5)
    L = sk.law(N, D, 2.0, 50.0, 80.0, 0.5, 0.4)
    E, A, B, al, be = sk.fit_law(N, D, L)
    assert abs(E - 2.0) < 1e-3 and abs(al - 0.5) < 1e-2 and abs(be - 0.4) < 1e-2


def test_closed_form_optimum_satisfies_first_order_condition():
    import wb3_1_b_compute_planner as cp
    E, A, B, al, be = cp.FITS["Hoffmann et al. 2022"]
    N, D = cp.optimum(5.76e23, E, A, B, al, be)
    assert abs(6 * N * D / 5.76e23 - 1) < 1e-12
    assert abs(al * A / N ** al - be * B / D ** be) / (al * A / N ** al) < 1e-9   # dL/dlogN = 0 on the constraint
