"""Tests for the chapter 10 Workbench (Volume III)."""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph10 as g  # noqa: E402
import memory10 as m  # noqa: E402
import wb3_10_b_reliability as R  # noqa: E402


def tiny():
    gr = g.Graph()
    gr.node("a", lambda s, c: {"x": s["x"] + 1}, "b")
    gr.node("b", lambda s, c: {"x": s["x"] * 2}, lambda s: "c" if s["x"] < 10 else g.END)
    gr.node("c", lambda s, c: {"approved": s["decision"]}, g.END, interrupt=True)
    return gr


def test_runner_pauses_at_human_checkpoint_and_resumes():
    d = pathlib.Path(tempfile.mkdtemp())
    st, status = g.run(tiny(), {"x": 1}, "a", g.Store(d), "t")
    assert status == "paused" and st["x"] == 4
    st, status = g.resume(tiny(), g.Store(d), "t", decision=True)
    assert status == "done" and st["approved"] is True


def test_step_limit_stops_a_cycle():
    gr = g.Graph()
    gr.node("loop", lambda s, c: {"n": s.get("n", 0) + 1}, "loop")
    st, status = g.run(gr, {}, "loop", g.Store(tempfile.mkdtemp()), "t", step_limit=5)
    assert status == "step limit" and st["n"] == 5


def test_outbox_idempotency():
    d = pathlib.Path(tempfile.mkdtemp())
    ob = g.Outbox(d / "o.jsonl")
    assert ob.send("k", {"a": 1}) == "done" and ob.send("k", {"a": 1}) == "already done" and len(ob.done()) == 1
    ob2 = g.Outbox(d / "p.jsonl", idempotent=False)
    ob2.send("k", {}), ob2.send("k", {})
    assert len(ob2.done()) == 2


def test_memory_filter_and_retention():
    r = m.leak_test(m.Memory(30, True))
    assert (r["queries"], r["leaks"], r["expired_returned"], r["deleted_returned"]) == (12, 0, 0, 0)
    assert m.leak_test(m.Memory(30, False))["leaks"] > 0


def test_step_formula_limits():
    a, w, e, _ = R.step(0.8, 0.0, 0.0, 3)
    assert abs(a - 0.8) < 1e-12 and abs(w - 0.2) < 1e-12 and e == 0
    a, w, e, _ = R.step(0.8, 1.0, 0.0, 0)
    assert abs(a - 0.8) < 1e-12 and w == 0 and abs(e - 0.2) < 1e-12
    for p, d, f, r in ((0.7, 0.9, 0.05, 2), (0.5, 0.6, 0.3, 4)):
        assert abs(sum(R.step(p, d, f, r)[:3]) - 1) < 1e-12


def test_step_formula_matches_simulation():
    rng = np.random.default_rng(3)
    fr, sm = R.step(0.7, 0.9, 0.05, 2), R.sim_step(0.7, 0.9, 0.05, 2, 100_000, rng)
    assert max(abs(a - b) for a, b in zip(fr[:3], sm[:3])) < 0.005


def test_expected_outputs_reproduce():
    for name in ("wb3_10_a_graph", "wb3_10_b_reliability", "lab_answer_wb3_10"):
        out = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True, check=True).stdout
        assert out == (HERE / "expected" / f"{name}.txt").read_text(encoding="utf-8"), name
