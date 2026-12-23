"""Tests for the chapter 9 Workbench (Volume III)."""
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve9 as sv  # noqa: E402

COST = sv.Cost(a=22.9, c=7.25, tp=5.19)
W = sv.workload(300, 0.6, 9001, prompt=(32, 128), out=(16, 128))


def test_littles_law_holds_exactly():
    for sc in ("static", "continuous"):
        r = sv.simulate(W, sc, B=16, cost=COST)
        lam_w = len(W) / r.end * np.mean([q.done - q.arrival for q in r.reqs])
        assert abs(r.area / r.end - lam_w) < 1e-9 * lam_w


def test_every_request_finishes_after_its_first_token():
    for sc in ("static", "continuous"):
        r = sv.simulate(W, sc, B=16, cost=COST)
        assert all(q.arrival <= q.first <= q.done for q in r.reqs)


def test_continuous_beats_static_on_latency_at_same_load():
    ms = {sc: sv.metrics(sv.simulate(W, sc, B=16, cost=COST), 2000, 200) for sc in ("static", "continuous")}
    assert ms["continuous"]["ttft99"] < ms["static"]["ttft99"]
    assert ms["continuous"]["attain"] > ms["static"]["attain"]


def test_single_request_alone_costs_prefill_plus_steps():
    w = [sv.Req(0, 0.0, 100, 10)]
    r = sv.simulate(w, "continuous", B=16, cost=COST)
    q = r.reqs[0]
    assert abs(q.first - 100 * 5.19) < 1e-9
    assert abs(q.done - (100 * 5.19 + 9 * (22.9 + 7.25))) < 1e-9


def test_paged_memory_admits_at_least_as_many_as_contiguous():
    a = sv.simulate(W, "continuous", B=16, mem_tokens=1024, memory="paged", cost=COST)
    b = sv.simulate(W, "continuous", B=16, mem_tokens=1024, memory="contiguous", max_new=128, cost=COST)
    assert a.peak_running >= b.peak_running


def test_prefix_cache_saves_exactly_the_shared_prefill():
    w = sv.workload(200, 0.5, 9002, prompt=(96, 192), out=(16, 128))
    off = sv.simulate(w, "continuous", B=16, shared=64, prefix_cache=False, cost=COST)
    on = sv.simulate(w, "continuous", B=16, shared=64, prefix_cache=True, cost=COST)
    assert off.prefill_tokens - on.prefill_tokens == 64 * len(w)


def test_kv_bytes():
    assert sv.kv_bytes_per_token(24, 2, 64) == 12288
    assert sv.kv_bytes_per_token(40, 40, 128) == 819200


def test_speculative_formula_matches_simulation():
    import wb3_9_b_spec_cascade as S
    rng = np.random.default_rng(1)
    for a, g in ((0.6, 4), (0.85, 6)):
        assert abs(S.simulate_tokens(a, g, 200_000, rng).mean() / S.tokens_per_call(a, g) - 1) < 0.01


def test_expected_outputs_reproduce():
    for name in ("wb3_9_a_serving", "wb3_9_b_spec_cascade", "lab_answer_wb3_9"):
        out = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True, check=True).stdout
        assert out == (HERE / "expected" / f"{name}.txt").read_text(encoding="utf-8"), name
