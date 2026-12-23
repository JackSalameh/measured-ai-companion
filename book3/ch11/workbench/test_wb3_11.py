"""Tests for the chapter 11 Workbench (Volume III)."""
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canary11 as c  # noqa: E402
import release11 as rel  # noqa: E402


def files(tag):
    return {n: f"{n}:{tag}".encode() for n in rel.PARTS}


def test_store_keeps_each_blob_once_and_ids_follow_content():
    root = pathlib.Path(tempfile.mkdtemp())
    s = rel.Store(root)
    a = files("a")
    b = dict(a, **{"prompt.txt": b"other"})
    ia, _ = s.put(a)
    ib, _ = s.put(b)
    ia2, _ = s.put(dict(a))
    assert ia == ia2 and ia != ib
    assert len(list((root / "objects").iterdir())) == 6


def test_rollback_restores_every_file_and_partial_rollback_is_detected():
    root = pathlib.Path(tempfile.mkdtemp())
    s, live = rel.Store(root / "s"), root / "live"
    ia, _ = s.put(files("a"))
    ib, _ = s.put(files("b"))
    rel.deploy(s, ia, live)
    rel.deploy(s, ib, live)
    rel.deploy(s, ia, live)
    assert rel.verify(s, live) == []
    assert all((live / n).read_bytes() == f"{n}:a".encode() for n in rel.PARTS)
    rel.deploy(s, ib, live)
    rel.deploy(s, ia, live, only={"model.json"})
    assert sorted(rel.verify(s, live)) == sorted(set(rel.PARTS) - {"model.json"})


def test_msprt_closed_form_matches_numerical_mixture():
    x0, n0, x1, n1, tau = 40, 2000, 60, 2000, 0.01
    p0, p1 = x0 / n0, x1 / n1
    v = p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1
    d = p1 - p0
    th = np.linspace(-0.2, 0.2, 400001)
    integrand = np.exp((th * d - th ** 2 / 2) / v) * np.exp(-th ** 2 / (2 * tau ** 2)) / (tau * math.sqrt(2 * math.pi))
    num = float(np.trapezoid(integrand, th))
    assert abs(num / float(c.msprt_lr(x0, n0, x1, n1, tau)) - 1) < 1e-6


def test_aa_type_one_error_fixed_peek_msprt():
    rng = np.random.default_rng(1)
    r = c.simulate(0.05, 0.05, 200, 200, 50, 20000, rng, 0.01)
    assert abs(np.mean(r["fixed"] >= 0) - 0.05) < 0.006
    assert np.mean(r["peek"] >= 0) > 0.25
    assert np.mean(r["msprt"] >= 0) < 0.05


def test_cusum_and_pchart_basics():
    assert c.cusum_alarm([100] * 10, 2000, 0.04, 0.05, 4.288) == 1   # 100 of 2000 adds 2.419 a day: alarm on day 2
    assert c.cusum_alarm([80] * 400, 2000, 0.04, 0.05, 4.288) == -1
    assert abs(c.pchart_ucl(0.04, 2000) - 0.0531453) < 1e-6


def test_expected_outputs_reproduce():
    for name in ("wb3_11_a_release", "wb3_11_b_canary", "lab_answer_wb3_11"):
        out = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True,
                             check=True, cwd=HERE).stdout
        assert out == (HERE / "expected" / f"{name}.txt").read_text(encoding="utf-8"), name
