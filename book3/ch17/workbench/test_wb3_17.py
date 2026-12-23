"""Tests for chapter 17 (Volume III)."""
import math
import pathlib
import subprocess
import sys

import tco17 as t

H = pathlib.Path(__file__).resolve().parent
MODE = {k: (v[1][1] if v[0] == "tri" else v[1][0]) for k, v in t.ASSUME.items()}


def test_costs_at_the_modes():
    a = t.per_request_api(MODE)
    assert math.isclose(a, 1.3 * (2500 * 2 + 150 * 10) * 0.9 / 1e6)
    assert math.isclose(t.api_cost(MODE), 60000 * a + 20 * 80)
    assert t.self_cost(MODE) == 2500 + 60 * 80                 # 78,000 calls fit on one server


def test_break_even_exists_only_if_a_server_beats_the_api_per_request():
    x = dict(MODE)
    assert t.break_even(x) == float("inf")                     # 2500 / (300000 / 1.3) > per-request API cost
    y = dict(MODE, capacity=2_000_000)
    v = t.break_even(y)
    assert v < float("inf")
    assert t.self_cost(y, v * 1.0001) <= t.api_cost(y, v * 1.0001) + 1e-6
    assert t.self_cost(y, v * 0.99) > t.api_cost(y, v * 0.99)
    z = dict(y, price_f=0.5)                                   # first touch on one server, reversed by the second
    assert t.first_touch(z) < 2_000_000 / 1.3 < t.break_even(z)
    assert t.self_cost(z, 1.6e6) > t.api_cost(z, 1.6e6)
    assert all(t.self_cost(z, t.break_even(z) * f) <= t.api_cost(z, t.break_even(z) * f) for f in (1.0001, 1.5, 3, 10))


def test_quantile_and_spearman():
    assert t.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert t.quantile([1, 2, float("inf")], 0.9) == float("inf")
    assert math.isclose(t.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(t.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


def test_sampling_is_reproducible():
    assert t.sample(5) == t.sample(5)


def test_outputs_match_expected():
    for script, exp in (("wb3_17_a_tco.py", "wb3_17_a.txt"), ("wb3_17_b_portability.py", "wb3_17_b.txt"), ("lab_answer_wb3_17.py", "lab_wb3_17.txt")):
        out = subprocess.run([sys.executable, script], cwd=H, capture_output=True, text=True, check=True).stdout
        assert out == (H / "expected" / exp).read_text()
