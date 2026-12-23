"""Tests for the chapter 4 Workbench (Volume III)."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import trainkit as tk  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb3_4_a_lora", "wb3_4_b_forget_distil", "p1_tune"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_gradients():
    out = run("ex4_gradcheck.py")
    absdiff = float(out.split("gradients: ")[1].split(" absolute")[0])
    assert absdiff < 1e-8


def test_adapter_starts_equal_to_base_and_merges_exactly():
    m = tk.Model(16, 10, 8, 8, 1)
    m.add_head("h", 3)
    X = np.random.default_rng(0).integers(0, 16, (20, 10))      # independent of Rng
    before = tk.logits_all(m, "h", X)
    m.add_lora(("Wq", "Wv"), 2, 2, 2)
    assert np.array_equal(before, tk.logits_all(m, "h", X))       # B = 0 at the start
    for k in m.lora:
        m.lora[k]["B"] = np.random.default_rng(1).normal(size=m.lora[k]["B"].shape)
    adapted = tk.logits_all(m, "h", X)
    m.merge()
    assert np.abs(adapted - tk.logits_all(m, "h", X)).max() < 1e-12 and m.count("lora") == 0


def test_soft_target_gradient_scaling():
    z = np.array([[0.3, -1.2, 2.0]])
    q = np.array([[0.2, 0.3, 0.5]])
    _, g = tk.xent(z, None, q, 2.0)
    assert np.allclose(g, 2.0 * (tk.softmax(z / 2.0) - q))


def test_wilson_contains_proportion():
    lo, hi = tk.wilson(5943, 6000)
    assert lo < 5943 / 6000 < hi and abs(lo - 0.9877) < 1e-4
