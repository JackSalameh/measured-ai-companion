"""Tests for the chapter 2 Workbench (Volume III)."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb3_2_a_arch_cost", "wb3_2_b_scan"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_mixtral_counts_match_volume_two():
    import wb3_2_a_arch_cost as a
    assert a.mixtral_params(a.C) == (46_702_792_704, 12_879_925_248)


def test_switch_loss_is_one_when_uniform_and_n_when_collapsed():
    import wb3_2_a_arch_cost as a
    assert abs(a.switch_aux([0.25] * 4, [0.25] * 4) - 1) < 1e-12
    assert a.switch_aux([1, 0, 0, 0], [1, 0, 0, 0]) == 4


def test_parallel_scan_equals_loop_on_new_data():
    import wb3_2_b_scan as s
    rs = np.random.default_rng(0)       # independent of the Rng stream used in the program
    a, b = np.exp(-rs.random((100, 3, 5))), rs.standard_normal((100, 3, 5))
    out, rounds = s.parallel_scan(a, b)
    assert np.abs(out - s.sequential(a, b)).max() < 1e-12 and rounds == 7
