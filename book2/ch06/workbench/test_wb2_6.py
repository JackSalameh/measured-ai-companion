"""Tests for the chapter 6 Workbench (Volume II)."""
import pathlib
import re
import subprocess
import sys

import numpy as np

import anomaly6 as an

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


def test_outputs_match_expected():
    for name in ("wb2_6_a_reconcile", "wb2_6_b_digits_anomalies", "ex6_itree"):
        assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_reconciliation_accounts_for_every_row():
    import gen6
    import recon6
    gen6.write()
    ledger, bank = recon6.load(gen6.LEDGER, gen6.OUT / "bank_statement.csv")
    pairs, report, _ = recon6.reconcile(ledger, bank)
    used_b = [b for _, _, bks, _ in pairs for b in bks]
    assert sorted(used_b) == sorted(r["bank_id"] for r in bank)
    ids = [p[1] for p in pairs if p[1] is not None]
    assert sorted(ids) == sorted(r["entry_id"] for r in ledger)


def test_benford_and_first_digit():
    assert abs(an.BENFORD.sum() - 1) < 1e-12
    assert list(an.first_digit([0.0314, 7, 120.5, 9.99e5])) == [3, 7, 1, 9]


def test_isolation_c_and_obvious_outlier():
    assert an.c(2) == 1.0 and abs(an.c(256) - 10.244) < 1e-3
    g = an.Rng(1)
    X = np.array([[g.normal(), g.normal()] for _ in range(500)] + [[8.0, 8.0]])
    s = an.IsolationForest(50, 128, 3).fit(X).score(X)
    assert int(np.argmax(s)) == 500


def test_robust_z_matches_definition():
    x = np.array([1.0, 2, 3, 4, 100])
    assert np.allclose(an.robust_z(x), 0.6745 * (x - 3) / 1.0)


def test_matlab_agrees():
    t = (HERE / "expected" / "matlab_ch6.txt").read_text()
    assert "payments: chi-square 4.979759 p 0.759737" in t and "ledger debits: chi-square 114.456385" in t
    assert re.search(r"robust z: 7 values", t)
