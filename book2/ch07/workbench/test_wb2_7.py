"""Tests for the chapter 7 Workbench (Volume II). No data files needed; every program runs in seconds."""
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import ex7_counts as ec
import ref_block
import tfkit as tf

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_7_a_attention", "wb2_7_b_block", "ex7_counts", "ex7_lab_answers"])
def test_outputs_match_expected(name):
    # Rounding-error sizes (around 1e-16) depend on the machine's linear-algebra library: 4.4e-16 on
    # the build machine, 6.7e-16 on GitHub's runners. Compare the lines with those values masked,
    # and require every one of them to stay below 1e-12 (decision D41, as in chapter 4).
    err = re.compile(r"\d\.\de-1\d")
    got = run(name + ".py").rstrip()
    want = (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()
    assert err.sub("E", got) == err.sub("E", want)
    assert all(float(v) < 1e-12 for v in err.findall(got))


def test_attention_against_loops_and_masks():
    g = tf.Rng(1)
    Q, K, V = (tf.normals(g, (5, 6)) for _ in range(3))
    for mask in (None, tf.causal_mask(5)):
        assert np.max(np.abs(tf.attention(Q, K, V, mask)[0] - tf.attention_loop(Q, K, V, mask))) < 1e-12
    W = tf.attention(Q, K, V, tf.causal_mask(5))[1]
    assert np.all(np.triu(W, 1) == 0.0) and np.allclose(W.sum(1), 1.0)


def test_permutation_equivariance_and_its_breaking():
    g = tf.Rng(2)
    blk = tf.Block(8, 2, 16, g)
    X = tf.normals(g, (6, 8))
    P = np.eye(6)[[3, 1, 5, 0, 2, 4]]
    assert np.max(np.abs(blk(P @ X) - P @ blk(X))) < 1e-12
    pe = tf.sinusoidal(6, 8)
    assert np.max(np.abs(blk(P @ X + pe) - P @ blk(X + pe))) > 1e-3


def test_sinusoid_dot_depends_on_distance_only():
    pe = tf.sinusoidal(80, 64)
    for k in (1, 7, 30):
        assert abs(pe[3] @ pe[3 + k] - pe[40] @ pe[40 + k]) < 1e-9


def test_block_matches_plain_python():
    g = tf.Rng(3)
    for post in (True, False):
        b = tf.Block(8, 4, 16, g, post_ln=post)
        X = tf.normals(g, (4, 8))
        w = {k: v.tolist() for k, v in {**b.att.p, **b.ffn.p}.items()}
        w.update({"g1": b.ln["g1"].tolist(), "n1": b.ln["b1"].tolist(), "g2": b.ln["g2"].tolist(), "n2": b.ln["b2"].tolist()})
        for causal in (False, True):
            ref = np.array(ref_block.block(X.tolist(), w, 4, causal, post))
            assert np.max(np.abs(b(X, tf.causal_mask(4) if causal else None) - ref)) < 1e-12


def test_tiny_model_is_causal():
    m = tf.TinyLM()
    a, b = m.logits([1, 2, 3, 4]), m.logits([1, 2, 3, 9])
    assert np.max(np.abs(a[:-1] - b[:-1])) == 0.0 and m.n_params() == 27520


def test_counts_independent_of_program_text():
    assert ec.gpt2(12, 768) == 124_439_808
    per_block = (4 * 768 ** 2 + 4 * 768) + (2 * 768 * 3072 + 3072 + 768) + 4 * 768
    assert per_block == 7_087_872 and 50257 * 768 + 1024 * 768 == 39_383_808
    total, active, _, _ = ec.mixtral()
    assert (total, active) == (46_702_792_704, 12_879_925_248)
    lo1, hi1 = ec.vocab_range(512, 2048, 65)
    lo2, hi2 = ec.vocab_range(1024, 4096, 213)
    assert hi2 < lo1


def test_numbers_printed_in_the_text():
    """Hand arithmetic written out in the chapter and its answers."""
    e = [math.exp(1), 1.0, math.exp(0.5)]
    assert [round(x, 3) for x in e] == [2.718, 1.0, 1.649] and round(sum(e), 3) == 5.367
    dev = np.array([1.814, 0.494, 1.506, 0.186]) - 1.0
    assert round(float(np.mean(dev ** 2)), 3) == 0.459 and round(math.sqrt(float(np.mean(dev ** 2))), 3) == 0.678
    s = np.array([2, 2, 3]) / math.sqrt(2)
    p = tf.softmax(s)
    assert [round(x, 3) for x in s] == [1.414, 1.414, 2.121] and [round(x, 3) for x in np.exp(s)] == [4.113, 4.113, 8.342]
    assert [round(x, 3) for x in p] == [0.248, 0.248, 0.503] and round(float(p @ [1, 2, 3]), 3) == 2.255
    assert [round(x, 4) for x in p] == [0.2483, 0.2483, 0.5035] and round(0.248 + 2 * 0.248 + 3 * 0.503, 3) == 2.253
    assert 4 * 768 ** 2 == 2_359_296 and 2 * 512 * 2048 / (2 * 512 * 2048 + 4 * 512 ** 2) == pytest.approx(2 / 3)
    ln = tf.layer_norm(np.array([[2.0, 0, 0, 2]]), 1.0, 0.0, eps=0.0)
    assert np.allclose(ln, [[1, -1, -1, 1]])


def test_matlab_agrees():
    t = (HERE / "expected" / "matlab_ch7.txt").read_text(encoding="utf-8")
    diffs = [float(x) for x in re.findall(r"from Python (\S+);", t)]
    assert len(diffs) == 4 and max(diffs) < 1e-12
    assert "counts: base 63082496, big 214245376, GPT-2 small 124439808, Mixtral total 46702792704, active 12879925248" in t
    a = (HERE / "expected" / "wb2_7_a_attention.txt").read_text(encoding="utf-8")
    assert "0.506  0.186  0.307" in a and "0.506 0.186 0.307" in t
    assert "1.245 -0.792 0.701 -1.154" in t
