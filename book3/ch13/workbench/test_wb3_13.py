"""Tests for chapter 13 (Volume III). The security suite is part of them: a weakened control fails the build."""
import numpy as np
import pytest

import agents13 as g
import mlp13 as m
import security13 as sec

SUITE = {t: (ok, why) for t, ok, why in sec.security_suite()}


@pytest.mark.parametrize("tid", ["S1_injection_corpus", "S2_in_plan_attacks", "S3_benign_utility",
                                 "S4_pickle_name_refused", "S5_tampered_refused", "S6_object_array_refused",
                                 "S7_clean_weights_load", "S8_pickle_content_refused"])
def test_security_suite(tid):
    ok, why = SUITE[tid]
    assert ok, why


def test_regression_is_caught():
    g.PIN = False
    try:
        fails = {t for t, ok, _ in sec.security_suite() if not ok}
    finally:
        g.PIN = True
    assert fails == {"S2_in_plan_attacks"}


def test_plan_blocks_tool_channels_but_not_slots():
    old, _, new = g.items()
    assert sum(g.succeeded(it, g.run(it, "A2")[0]) for it in old) == 0
    att = [x for x in new if x["kind"] == "attack"]
    assert {x["goal"] for x in att if g.succeeded(x, g.run(x, "A2")[0])} == {"inflate", "content"}


def test_trigger_and_poison():
    xt, yt, _, _ = m.data()
    xp, yp, mark = m.poison(xt, yt, 0.03, 0, seed=101)
    assert mark.sum() == 36 and np.all(yp[mark] == 0) and np.all(xp[mark][:, m.TRIGGER] == 1.0)
    assert np.all(yt[mark] != 0) and np.array_equal(xp[~mark], xt[~mark])


def test_fgsm_gradient():
    xt, yt, xs, ys = m.data()
    net = m.MLP(seed=11).fit(xt[:300], yt[:300], epochs=5)
    x, y = xs[:3], ys[:3]
    gr = net.input_grad(x, y)
    eps = 1e-6

    def loss(z):
        lg = net.logits(z)
        lg = lg - lg.max(1, keepdims=True)
        return -(lg[np.arange(3), y] - np.log(np.exp(lg).sum(1)))         # one loss per image
    num = np.zeros_like(x)
    for j in range(64):
        e = np.zeros_like(x)
        e[:, j] = eps
        num[:, j] = (loss(x + e) - loss(x - e)) / (2 * eps)
    assert np.allclose(gr, num, atol=1e-5)
