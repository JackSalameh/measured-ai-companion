"""Tests for chapter 8 (Volume III). Run: python -m pytest -q test_wb3_8.py
The test that needs the CWRU files is skipped when MEASUREDAI_CWRU is not set."""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import attr8 as A
import sup8 as T
import wb3_8_c_detectors as C

HERE = pathlib.Path(__file__).resolve().parent
CWRU = pytest.mark.skipif(not os.environ.get("MEASUREDAI_CWRU"), reason="CWRU files not available")


def test_input_gradient_matches_finite_differences():
    net = A.cnn.make(8101)
    x = np.random.default_rng(8401).standard_normal((1, 1, 2048))
    gr = A.grad(net, x, 1)[0, 0]
    for i in (5, 300, 1500, 2040):
        e = np.zeros_like(x); e[0, 0, i] = 1e-6
        num = (A.logits(net, x + e)[0, 1] - A.logits(net, x - e)[0, 1]) / 2e-6
        assert num == pytest.approx(gr[i], rel=1e-4, abs=1e-8)


def test_integrated_gradients_completeness_and_linear_case():
    net = A.cnn.make(8101)
    x = np.random.default_rng(8402).standard_normal((3, 1, 2048))
    c = np.array([0, 1, 2])
    ig = A.integrated_gradients(net, x, c, m=256)
    assert A.completeness_error(net, x, c, ig).max() < 0.01
    lin = A.cnn.make(8101)                          # with every ReLU active and no pooling switch, IG = x * gradient
    xs = x[:1] * 1e-3                               # tiny input: the activation pattern hardly changes on the path
    ig_s = A.integrated_gradients(lin, xs, np.array([0]), m=16)
    gx = A.grad(lin, xs, np.array([0])) * xs
    assert np.abs(ig_s - gx).sum() / np.abs(gx).sum() < 0.05


def test_randomize_replaces_only_named_layers():
    net = A.cnn.make(711)
    r = A.randomize(A.copy_net(net), "dense")
    assert not np.allclose(r.layers[6].p["W"], net.layers[6].p["W"])
    assert np.allclose(r.layers[3].p["W"], net.layers[3].p["W"]) and np.allclose(r.layers[0].p["W"], net.layers[0].p["W"])
    r2 = A.randomize(A.copy_net(net), "conv1")
    assert not np.allclose(r2.layers[0].p["W"], net.layers[0].p["W"])


def test_spearman_and_probe():
    a = np.arange(10.0)
    assert A.spearman(a, a ** 3) == pytest.approx(1.0) and A.spearman(a, -a) == pytest.approx(-1.0)
    g = np.random.default_rng(8403)
    H = np.vstack([g.normal(-3, 1, (50, 2)), g.normal(3, 1, (50, 2))])
    y = np.repeat([0, 1], 50)
    ptr, pte = A.logistic_probe(H, y, H, 2)
    assert (pte == y).mean() > 0.97


def test_toy_and_sae_gradients():
    g = np.random.default_rng(0)
    W, b = g.normal(size=(2, 5)), g.normal(size=5) * 0.1
    X, I, e = T.features(g, 64, 5, 0.5), 0.7 ** np.arange(5), 1e-6
    _, gW, _ = T.toy_loss_grad(W, b, X, I)
    for i, j in ((0, 0), (1, 3)):
        Wp, Wm = W.copy(), W.copy(); Wp[i, j] += e; Wm[i, j] -= e
        num = (T.toy_loss_grad(Wp, b, X, I)[0] - T.toy_loss_grad(Wm, b, X, I)[0]) / (2 * e)
        assert num == pytest.approx(gW[i, j], rel=1e-5, abs=1e-9)
    P = [g.normal(size=(5, 2)), g.normal(size=5) * 0.1, g.normal(size=(2, 5)), g.normal(size=2) * 0.1]
    H = g.normal(size=(32, 2))
    _, G = T.sae_loss_grad(P, H, 0.1)
    Q = [p.copy() for p in P]; Q[0][1, 1] += e
    lp = T.sae_loss_grad(Q, H, 0.1)[0]; Q[0][1, 1] -= 2 * e
    assert (lp - T.sae_loss_grad(Q, H, 0.1)[0]) / (2 * e) == pytest.approx(G[0][1, 1], rel=1e-5, abs=1e-9)


def test_dimensionality_known_cases():
    assert T.dimensionality(np.array([[1, -1, 0.0], [0, 0, 1]])) == pytest.approx([0.5, 0.5, 1.0])
    a = np.deg2rad(np.arange(5) * 72)
    assert T.dimensionality(np.vstack([np.cos(a), np.sin(a)])) == pytest.approx([0.4] * 5)


def test_detector_items_and_wilson():
    rows, una, alone, nprob, nsamp = C.items()
    assert (len(rows), una, alone, nprob, nsamp) == (286, 192, 2, 60, 480)
    assert sum(r[1] for r in rows) == 53
    assert all(0.0 <= r[2] <= 1.0 for r in rows)
    lo, hi = C.wilson(53, 53)
    assert round(lo, 3) == 0.932 and hi == pytest.approx(1.0)


@pytest.mark.parametrize("script", ["wb3_8_b_superposition_sae.py", "wb3_8_c_detectors.py", "lab_answer_wb3_8.py"])
def test_expected_outputs_reproduce(script):
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=HERE, check=True).stdout
    assert out == (HERE / "expected" / (script[:-3] + ".txt")).read_text(encoding="utf-8")


@CWRU
def test_attribution_output_reproduces():
    out = subprocess.run([sys.executable, "wb3_8_a_attribution_probe.py"], capture_output=True, text=True, cwd=HERE, check=True).stdout
    assert out == (HERE / "expected" / "wb3_8_a_attribution_probe.txt").read_text(encoding="utf-8")
