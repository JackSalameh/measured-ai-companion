"""Tests for the chapter 8 Workbench (Volume II). No model download is needed: the measurements made on
the author's PC are replayed from expected/recorded."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import ex8_quant as eq
import kvlm
import wb2_8_a_memory as wm
import wb2_8_b_harness as hb

HERE = pathlib.Path(__file__).parent
TIMING = re.compile(r"^4  wall-clock.*$", re.M)


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_8_a_memory", "wb2_8_b_harness", "ex8_kvcache", "ex8_quant", "ex8_recorded"])
def test_outputs_match_expected(name):
    got, exp = run(name + ".py"), (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")
    assert TIMING.sub("", got).rstrip() == TIMING.sub("", exp).rstrip()


def test_cache_equals_full_recomputation():
    m = kvlm.tf.TinyLM()
    c = kvlm.CachedLM(m)
    seq = [3, 9, 27, 17, 51, 25, 11, 33, 40, 2]
    for t, tok in enumerate(seq):
        assert np.max(np.abs(c.step(tok) - m.logits(seq[: t + 1])[-1])) < 1e-12
    assert c.cache_bytes() == 2 * 2 * len(seq) * 32 * 8 == wm.kv_bytes(json.loads((HERE / "configs" / "tinylm.json").read_text()), len(seq), 8)


def test_calculator_matches_runtime_and_chapter_7():
    cfg = {p.stem: json.loads(p.read_text()) for p in (HERE / "configs").glob("*.json")}
    assert wm.params(cfg["gpt2-small"])[0] == 124_439_808
    assert wm.params(cfg["mixtral-8x7b"]) == (46_702_792_704, 12_879_925_248)
    assert wm.params(cfg["tinylm"])[0] == 27_520
    q = cfg["qwen2.5-0.5b"]
    assert wm.params(q, separate_output=True)[0] == 630_167_424
    assert wm.kv_bytes(q, 4096) == 48 * 2 ** 20


def test_quantization_formats():
    x = np.array([1.0, 1.00390625, 3.14159265, -2.5e-3], dtype=np.float32)
    assert eq.to_bfloat16(x).tolist() == [1.0, 1.0, 3.140625, np.float32(-0.0025024414).item()]
    w = np.linspace(-1, 1, 64)
    deq, q, s = eq.block_quant(w, 8)
    assert np.max(np.abs(q)) == 127 and np.max(np.abs(deq - w)) <= np.max(s) / 2 + 1e-12
    assert np.max(np.abs(eq.block_quant(w, 4)[1])) == 7


def test_t_table_against_scipy():
    from scipy.stats import t
    assert all(abs(round(t.ppf(0.975, k), 3) - hb.T975[k - 1]) < 1e-9 for k in range(1, 31))


def test_recorded_files_unchanged():
    """Checksums of the recorded run as staged from the author's PC on 6 Dec 2026 (line endings normalized)."""
    sums = json.loads((HERE / "expected" / "recorded" / "SHA256SUMS.json").read_text())
    for name, digest in sums.items():
        assert hashlib.sha256((HERE / "expected" / "recorded" / name).read_bytes()).hexdigest() == digest


def test_numbers_in_answers():
    assert 2 * 32 * 8 * 128 * 2 * 8192 == 2 ** 30
    assert round(8.0e9 * 4.5 / 8 / 2 ** 30, 2) == 4.19
    assert round(512 / 155.48, 2) == 3.29 and round(128 / 33.52, 2) == 3.82


def test_matlab_agrees():
    t = (HERE / "expected" / "matlab_ch8.txt").read_text(encoding="utf-8")
    assert "qwen params tied 494032768 untied 630167424" in t and "kv 4096 tokens 50331648 bytes" in t
    py = (HERE / "expected" / "ex8_recorded.txt").read_text(encoding="utf-8")
    for m in re.finditer(r"interval (\S+) (\S+) (\S+) (\S+)$", t, re.M):
        assert f"{float(m.group(2)):.2f} s [{float(m.group(3)):.2f}, {float(m.group(4)):.2f}]" in py, m.group(0)
    assert re.search(r"paired ppl mean 0\.0091 lo 0\.0026 hi 0\.0155", t)


def test_adapter_builds_the_recorded_request():
    """The request built through Volume I's adapter has the body the recorded run sent."""
    req = hb.build_request("http://127.0.0.1:8080/v1", "qwen2.5-0.5b-instruct-q4_k_m", {"cache_prompt": False})
    body = json.loads(req.data)
    rec = json.loads((HERE / "expected" / "recorded" / "run8_q4_k_m_nocache.jsonl").read_text().splitlines()[0])
    assert hb.adapter() is not None and req.full_url.endswith("/v1/chat/completions")
    assert body["messages"][0]["content"] == hb.PROMPT and {k: body[k] for k in rec["settings"]} == rec["settings"]
