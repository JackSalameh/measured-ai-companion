"""Tests for chapter 6 (Volume III). Run: python -m pytest -q test_wb3_6.py"""
import hashlib
import subprocess
import sys

import numpy as np

import forecast6 as F


def test_quantile_type7_matches_numpy():
    x = np.array([3.0, -1.0, 2.5, 7.0, 0.0, 4.0, 1.0, -2.0, 6.0, 5.0])
    for p in (0.0, 0.1, 0.25, 0.5, 0.9, 1.0):
        assert abs(F.q7(x, p) - np.quantile(x, p)) < 1e-12


def test_no_lookahead():
    """Changing values after the origin must not change any forecaster's output."""
    y = F.make_series()["T2"]
    z = y.copy()
    z[500:] += 1000.0
    for name, f in {**F.SYN_METHODS, "drift": F.f_drift}.items():
        assert np.allclose(f(y[:500], 24), f(z[:500], 24)), name


def test_seasonal_naive_exact_on_periodic():
    t = np.arange(240)
    y = 10 + np.sin(2 * np.pi * t / 24) + (t % 24 == 5)
    y[30] += 2.0          # one in-sample irregularity, so that the scale is not zero
    S = {"p": y}
    rows = F.rolling(S, {"snaive": F.SYN_METHODS["snaive"], "naive": F.SYN_METHODS["naive"]}, [120, 144, 168, 192], 24)
    for r in rows:
        r["lo"], r["hi"] = r["point"] - 1, r["point"] + 1
    sc = F.score(rows, S, 24)
    assert sc["snaive"]["mase"] < 1e-12


def test_mase_undefined_when_history_repeats_exactly():
    """Hyndman and Koehler: the scale is zero when the in-sample (seasonal) naive errors are all zero."""
    import pytest
    t = np.arange(96)
    y = 5.0 + np.sin(2 * np.pi * t / 24)
    y = np.round(y, 12)
    rows = [dict(series="p", origin=72, h=i + 1, method="snaive", point=float(y[72 - 24 + i]), lo=0.0, hi=10.0) for i in range(24)]
    with pytest.raises(ValueError):
        F.score(rows, {"p": y}, 24)


def test_mase_scale_free():
    S = F.make_series()
    sub = {"S1": S["S1"]}
    rows = [r for r in F.read_csv(F.HERE / "expected" / "baselines_syn.csv") if r["series"] == "S1"]
    a = F.score(rows, sub, 24)
    k, c = 3.7, -12.0
    rows2 = [dict(r, point=k * r["point"] + c, lo=k * r["lo"] + c, hi=k * r["hi"] + c) for r in rows]
    b = F.score(rows2, {"S1": k * S["S1"] + c}, 24)
    for m in a:
        assert abs(a[m]["mase"] - b[m]["mase"]) < 1e-9
        assert abs(a[m]["width"] - b[m]["width"]) < 1e-9


def test_hw_grid_respects_restriction():
    _, (a, b, g) = F.hw_fit(F.make_series()["S2"][:480], 24)
    assert 0 <= g * (1 - a) <= 1 - a and b <= 1


def test_protocol_rejects_damage():
    S = F.make_series()
    test = F.ORIGINS[F.N_CAL:]
    rows = F.read_csv(F.HERE / "recorded" / "chronos_syn.csv")
    rows = [r for r in rows if r["origin"] in test]
    assert F.check_protocol(rows, S, test, F.H) == []
    assert F.check_protocol(rows[1:], S, test, F.H)
    assert F.check_protocol(rows + rows[:1], S, test, F.H)


def test_recorded_files_unchanged():
    want = {"chronos_syn.csv": "31290b1481241f2ec09788ab00fef44e5230e38f1bc47dfff1abc15b7de79f43",
            "chronos_ims.csv": "6ca57eafcd129d0dec4b2ea4e62541592641e2963371e96f7d99d745bc036c8b"}
    for n, h in want.items():
        assert hashlib.sha256((F.HERE / "recorded" / n).read_bytes()).hexdigest() == h


def test_expected_outputs_reproduce():
    for script in ("wb3_6_a_baselines.py", "wb3_6_b_harness.py", "lab_answer_wb3_6.py"):
        out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=F.HERE, check=True).stdout
        want = (F.HERE / "expected" / (script[:-3] + ".txt")).read_text(encoding="utf-8")
        strip = lambda s: "\n".join(l for l in s.splitlines() if "forecasts made in" not in l)
        assert strip(out) == strip(want), script
