"""Tests for the chapter 5 Workbench (Volume II). They need the CWRU files (ch03/workbench/get_cwru.py)."""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import eval5 as ev

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_5_a_curves", "wb2_5_b_calibration_intervals"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_roc_area_equals_pair_count_with_ties():
    g = ev.Rng(5)
    y = np.array([g.index(2) for _ in range(300)])
    s = np.array([g.index(20) for _ in range(300)]) / 20.0          # many ties
    f, t, _ = ev.roc_points(y, s)
    assert abs(ev.auc_trapezoid(f, t) - ev.auc_rank(y, s)) < 1e-12


def test_hand_example():
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2])
    assert ev.auc_rank(y, s) == 0.75 and abs(ev.average_precision(y, s) - (0.25 + 0.25 + 0.1875 + 0.25 * 4 / 7)) < 1e-12


def test_bootstrap_binomial_is_exact_limit():
    """With many resamples, the percentile bootstrap of k/n approaches the binomial-quantile interval."""
    k, n = 9, 11
    data = np.array([1] * k + [0] * (n - k))
    reps = ev.bootstrap(lambda i: data[i].mean(), n, 4000, 7)
    assert ev.percentile(reps) == ev.boot_binomial_exact(k, n)


def test_temperature_does_not_change_predictions():
    z = np.array([[2.0, 0.5, -1.0], [0.1, 0.3, 0.2]])
    assert (ev.softmax(z, 0.3).argmax(1) == ev.softmax(z, 7.0).argmax(1)).all()


def test_matlab_agrees():
    t = (HERE / "expected" / "matlab_ch5.txt").read_text()
    vals = [float(v) for v in re.findall(r"difference (\S+)$", t, re.M)]
    assert len(vals) == 5 and max(vals) < 1e-12
