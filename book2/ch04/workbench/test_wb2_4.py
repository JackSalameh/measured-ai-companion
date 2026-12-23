"""Tests for the chapter 4 Workbench (Volume II). They need the CWRU files (see ch03/workbench/get_cwru.py).
The two training scripts print run times; those are removed before comparing with expected/."""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import cnn
import nn

HERE = pathlib.Path(__file__).parent


def _have_data():
    if (HERE / "out" / "segments.npz").exists():
        return True
    try:
        nn.cwru.folder()
        return True
    except FileNotFoundError:
        return False


# Programs that read the CWRU segments are skipped, not failed, when the data has not been downloaded.
needs_data = pytest.mark.skipif(not _have_data(), reason="needs the CWRU bearing data: run ch03's get_cwru.py and set MEASUREDAI_CWRU")
TIME = re.compile(r"\s+\d+(\.\d+)?s\b")


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


def strip(text):
    lines = [ln for ln in text.splitlines() if "total training time" not in ln]
    return "\n".join(TIME.sub("", ln).rstrip() for ln in lines).replace("    time", "").rstrip()


def test_shapes_and_parameter_count():
    assert cnn.shapes() == (249, 62, 55, 312)
    assert cnn.make(411).n_params() == 1611


def test_gradients_match_finite_differences():
    import ex4_gradcheck
    assert max(r[2] for r in ex4_gradcheck.check()) < 1e-6


def test_matlab_agrees():
    t = (HERE / "expected" / "matlab_ch4.txt").read_text()
    vals = [float(v) for v in re.findall(r"^(?:logits|g\w+) ([0-9.]+e[-+][0-9]+)$", t, re.M)]
    assert len(vals) == 7 and "matlab 1.61020459354 python 1.61020459354" in t
    assert vals and max(vals) < 1e-12


@pytest.mark.parametrize("name", [pytest.param("wb2_4_a_training_loop", marks=needs_data),
                                  pytest.param("wb2_4_b_network_vs_baseline", marks=needs_data),
                                  pytest.param("ex4_lab_answers", marks=needs_data), "ex4_gradcheck"])
def test_outputs_match_expected(name):
    got, exp = strip(run(name + ".py")), strip((HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8"))
    if name == "ex4_gradcheck":
        # Finite-difference errors near 1e-9 depend on the linear-algebra library (found 2026-12-06:
        # 6.7e-09 on the build machine, 2.3e-09 on another). Compare the lines with the errors masked,
        # and require every error to stay below 1e-6, the threshold the chapter uses.
        num = re.compile(r"\d\.\de-\d\d")
        assert num.sub("E", got) == num.sub("E", exp)
        assert max(float(x) for x in num.findall(got)) < 1e-6
        return
    assert got == exp
