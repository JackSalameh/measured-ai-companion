"""Tests for the chapter 12 Workbench (Volume III)."""
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assure12 as asr  # noqa: E402
import evalstats12 as es  # noqa: E402


def test_clustered_se_limits():
    s = np.array([1, 1, 0, 0, 1, 1, 0, 0], float)
    same = np.array([0, 0, 1, 1, 2, 2, 3, 3])          # clusters of identical scores: 4 independent units
    assert abs(es.clustered_se(s, same) - math.sqrt(0.25 / 4)) < 1e-12
    single = np.arange(8)                               # clusters of one: the naive standard error
    assert abs(es.clustered_se(s, single) - es.naive_se(s)) < 1e-12


def test_sample_size_and_mde_are_inverse():
    om = 0.1776
    n = es.sample_size(om, 0.05)
    assert abs(es.mde(om, n) - 0.05) < 1e-12
    assert abs(es.sample_size(1 / 9, 0.03) - 969.0) < 1.0        # Miller (2024): about 969


def test_holm_and_bh_on_a_known_case():
    p = [0.01, 0.04, 0.03, 0.005]
    assert list(es.holm(p, 0.05)) == [True, False, False, True]
    assert list(es.bh(p, 0.05)) == [True, True, True, True]
    assert list(es.bh([0.02, 0.9], 0.05)) == [True, False]
    # Benjamini-Yekutieli divides q by 1 + 1/2 + 1/3 + 1/4 = 2.0833: thresholds 0.006, 0.012, 0.018, 0.024
    assert list(es.by(p, 0.05)) == [True, False, False, True]


def test_signflip_detects_a_clear_difference_and_not_a_null():
    rng = np.random.default_rng(3)
    a = np.ones(40)
    b = np.zeros(40)
    assert es.signflip_p(a, b, 20000, rng) < 1e-3
    assert es.signflip_p(a, a, 2000, rng) == 1.0


def test_assurance_cases_check_and_tamper():
    for name in ("case_p1.json", "case_p2.json"):
        case = json.loads((HERE / "expected" / name).read_text(encoding="utf-8"))
        assert asr.check(case)["ok"], name
    case = json.loads((HERE / "expected" / "case_p2.json").read_text(encoding="utf-8"))
    case["nodes"][-1]["evidence"]["sha256"] = "0" * 64
    assert not asr.check(case)["ok"]


def test_expected_outputs_reproduce():
    for name in ("wb3_12_a_stats", "wb3_12_b_assurance", "lab_answer_wb3_12"):
        out = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True,
                             check=True, cwd=HERE).stdout
        assert out == (HERE / "expected" / f"{name}.txt").read_text(encoding="utf-8"), name
