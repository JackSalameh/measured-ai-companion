"""Tests for chapter 7 (Volume III). Run: python -m pytest -q test_wb3_7.py
Tests that need the CWRU files are skipped when MEASUREDAI_CWRU is not set."""
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import drift7 as D
import edge7 as E
import report7 as R
import shift7 as S

HERE = pathlib.Path(__file__).resolve().parent
CWRU = pytest.mark.skipif(not os.environ.get("MEASUREDAI_CWRU"), reason="CWRU files not available")


def test_conformal_rank_and_infinite_case():
    s = np.arange(1, 111) / 1000.0                           # scores 0.001 .. 0.110, sorted
    assert S.conformal_threshold(1 - s, 0.1) == pytest.approx(0.100)   # rank ceil(111 * 0.9) = 100
    assert S.conformal_threshold(1 - s[:5], 0.1) == np.inf             # rank 6 > n = 5
    assert math.isinf(D.conformal_radius([1.0, 2.0, 3.0], 0.2))         # rank ceil(4 * 0.8) = 4 > 3
    assert D.conformal_radius(list(range(1, 11)), 0.2) == 9             # n = 10 -> rank 9


def test_conformal_coverage_exchangeable():
    """Average coverage over many calibration draws lies in [1 - alpha, 1 - alpha + 1/(n + 1)]."""
    g = np.random.default_rng(7206)
    n, alpha, reps = 19, 0.2, 20000
    cal = g.standard_normal((reps, n))
    new = g.standard_normal(reps)
    k = math.ceil((n + 1) * (1 - alpha))
    q = np.sort(np.abs(cal), axis=1)[:, k - 1]
    cov = np.mean(np.abs(new) <= q)
    se = math.sqrt(0.8 * 0.2 / reps)
    assert 1 - alpha - 4 * se <= cov <= 1 - alpha + 1 / (n + 1) + 4 * se


def test_conformal_sets_rule():
    P = np.array([[0.80, 0.15, 0.05], [0.40, 0.35, 0.25]])
    C = S.conformal_sets(P, 0.227)                           # class in the set when p >= 0.773
    assert C.tolist() == [[True, False, False], [False, False, False]]


def test_cusum_page():
    z = np.zeros(50)
    assert D.cusum_alarms(z, 0.5, 5, 0) == []
    z[20:] = 2.0                                             # S grows by 1.5 per step: 1.5, 3, 4.5, 6 > 5
    assert D.cusum_alarms(z, 0.5, 5, 0)[0] == 23
    al = D.cusum_alarms(z, 0.5, 5, 0)
    assert al[1] - al[0] == 4                                # restart at 0 after each alarm


def test_ks_stephens_matches_matlab():
    C, _ = D.ims()
    x = C["rms_b1"]
    d = D.ks_stat(x[:150], x[150:186])
    assert D.ks_p_stephens(d, 150, 36) == pytest.approx(0.1428, abs=5e-5)   # MATLAB kstest2, g5_ch07_matlab.txt


def test_quantization_error_bound_and_size():
    W = np.random.default_rng(7207).standard_normal((16, 8, 8))
    s = np.max(np.abs(W)) / 127
    Q = E.q_sym(W)
    assert np.max(np.abs(Q - W)) <= s / 2 + 1e-15
    assert set(np.unique(np.round(Q / s)).astype(int)) <= set(range(-127, 128))
    c1, c2, d = E.macs()
    assert (c1, c2, d) == (127488, 56320, 48)
    net = E.cnn.make(711)
    assert net.n_params() == 1611
    assert 1584 * 1 + 27 * 4 == 1692 and 1611 * 4 == 6444


def test_report_checker():
    facts = {"alarm_time": "03:22 on 16 February 2004", "lead_time_hours": "74.7"}
    assert R.check_free("Alarm at 03:22 on 16 February 2004, 74.7 hours before the end.", facts)["unsupported"] == []
    assert R.check_free("Alarm at 03:22, 75 hours before the end.", facts)["unsupported"] == ["75"]
    filled, unknown, own = R.fill_slots("Alarm at {alarm_time}; {lead_hours} h; 3 bearings.", facts)
    assert "03:22 on 16 February 2004" in filled and unknown == ["lead_hours"] and own == ["3"]


def test_lead_time_and_false_alarm_arithmetic():
    from datetime import datetime
    lead = (datetime(2004, 2, 19, 6, 2) - datetime(2004, 2, 16, 3, 22)).total_seconds() / 3600
    assert round(lead, 1) == 74.7
    assert round(1195 * 10 / 60 / 24, 1) == 8.3 and 1008 * 10 / 60 / 24 == 7.0


def test_recorded_files_unchanged():
    raw = (HERE / "recorded" / "reports.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "2af73810d3324a02db7a5cc36b117b0b3d583b9c86e1efd36ba44c998846eb0b"
    facts = json.loads((HERE / "expected" / "facts7.json").read_text(encoding="utf-8"))
    assert facts["alarm_time"] == "03:22 on 16 February 2004"


@pytest.mark.parametrize("script", ["wb3_7_b_drift_report.py", "wb3_7_c_report_check.py"])
def test_expected_outputs_reproduce(script):
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=HERE, check=True).stdout
    assert out == (HERE / "expected" / (script[:-3] + ".txt")).read_text(encoding="utf-8")


@CWRU
def test_shift_and_conformal_output_reproduces():
    out = subprocess.run([sys.executable, "wb3_7_a_shift_conformal.py"], capture_output=True, text=True, cwd=HERE, check=True).stdout
    assert out == (HERE / "expected" / "wb3_7_a_shift_conformal.txt").read_text(encoding="utf-8")


@CWRU
def test_lab_answer_reproduces():
    out = subprocess.run([sys.executable, "lab_answer_wb3_7.py"], capture_output=True, text=True, cwd=HERE, check=True).stdout
    assert out == (HERE / "expected" / "lab_answer_wb3_7.txt").read_text(encoding="utf-8")


@CWRU
def test_pools_are_disjoint_in_time():
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    assert not (fit & cal).any() and not (fit & test).any() and not (cal & test).any()
    assert (fit | cal | test).all()
    for f in np.unique(files):
        m = files == f
        assert pos[m & fit].max() < pos[m & cal].min() and pos[m & cal].max() < pos[m & test].min()
