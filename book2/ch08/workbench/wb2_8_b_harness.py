"""WB2.8-b Local run harness: time a model through the Volume I adapter and report it honestly.

The request is built by the chat-completions back end of Volume I's adapter (WB1.9-b, ChatCompletions)
when that file is found; the harness then times the call and keeps the server's own timings, which the
adapter's Result does not carry. The recorded run of 6 December 2026 was made with an earlier version of
this file that built the identical request body itself.

The harness sends the same prompt to one back end several times, after warm-up calls that are not
counted, and reports for each run the wall-clock latency, the generated tokens and their rate, and,
when the server returns them, its own timings of the prompt phase (prefill) and the generation
phase (decode). It then gives the mean and a 95% t-interval for each quantity.

  python wb2_8_b_harness.py                        replay the recorded run (no model, no network)
  python wb2_8_b_harness.py live http://127.0.0.1:8080/v1 qwen2.5-0.5b-q4  out.jsonl
                                                   live run against a local server that accepts
                                                   POST {base}/chat/completions (for example
                                                   llama.cpp's llama-server); writes one line per run
  add --no-prompt-cache to send llama-server's "cache_prompt": false, so that the prompt is processed
  again on every call instead of being reused from the server's cache

Only the standard library is used, so the harness runs on a machine with plain Python. The live
mode sends the prompt only to the address you give (keep it on 127.0.0.1 for a local model).
"""
import datetime as dt
import json
import math
import pathlib
import platform
import statistics
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RECORDED = HERE / "expected" / "recorded" / "run8_q4_k_m_nocache.jsonl"
PROMPT = ("A customer writes: 'The discount code did not apply to order 8892.' "
          "Reply in two sentences as a helpdesk agent.")
SETTINGS = {"max_tokens": 64, "temperature": 0, "seed": 8201}
WARMUP, RUNS = 2, 10

# Two-sided 95% quantiles of Student's t for 1 to 30 degrees of freedom (checked against SciPy in the tests).
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_interval(xs):
    """Mean and 95% t-interval of a list of measurements (independent runs assumed)."""
    n = len(xs)
    m = statistics.fmean(xs)
    h = T975[n - 2] * statistics.stdev(xs) / math.sqrt(n)
    return m, m - h, m + h


def adapter():
    """Volume I's adapter module (book1/ch09/workbench/wb1_9_b_adapter.py in the companion repository, or beside this file)."""
    import importlib.util
    cands = [HERE / "wb1_9_b_adapter.py"] + [p / sub / "ch09" / "workbench" / "wb1_9_b_adapter.py"
                                             for p in HERE.parents for sub in ("books/book1-foundations", "book1")]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("wb1_9_b_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_request(base, model, extra=None):
    settings = {**SETTINGS, **(extra or {})}
    ad = adapter()
    if ad is not None:
        return ad.ChatCompletions("local", base, model).request(PROMPT, settings)
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], **settings}
    return urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                  {"Content-Type": "application/json"})


def call(base, model, extra=None):
    req = build_request(base, model, extra)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    latency = time.perf_counter() - t0
    usage, tim = data.get("usage") or {}, data.get("timings") or {}
    return {"latency_s": round(latency, 4), "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "prompt_processed": tim.get("prompt_n"), "prefill_tok_s": tim.get("prompt_per_second"),
            "decode_tok_s": tim.get("predicted_per_second"),
            "text": data["choices"][0]["message"]["content"]}


def live(base, model, out, extra=None):
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    machine = f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}"
    for _ in range(WARMUP):
        call(base, model, extra)
    rows = []
    for i in range(RUNS):
        r = call(base, model, extra)
        r.update({"run": i + 1, "model": model, "when": stamp, "machine": machine, "settings": {**SETTINGS, **(extra or {})}})
        rows.append(r)
    pathlib.Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def report(rows, label):
    print(f"WB2.8-b  Local run harness: {label}")
    print(f"   model {rows[0]['model']}; {len(rows)} counted runs after {WARMUP} warm-up calls; settings {rows[0]['settings']}")
    print(f"   machine: {rows[0]['machine']}; recorded {rows[0]['when']}")
    print(f"   prompt tokens {rows[0]['prompt_tokens']}; prompt tokens processed by the server per run "
          f"{sorted({r.get('prompt_processed') for r in rows}, key=str)}; output tokens per run {sorted({r['output_tokens'] for r in rows})}")
    for key, name, unit in (("latency_s", "latency of one call", "s"), ("tok_s", "generated tokens per second of wall-clock", "tok/s"),
                            ("prefill_tok_s", "server: prompt phase", "tok/s"), ("decode_tok_s", "server: generation phase", "tok/s")):
        xs = [r["output_tokens"] / r["latency_s"] for r in rows] if key == "tok_s" else [r[key] for r in rows]
        if any(x is None for x in xs):
            continue
        m, lo, hi = t_interval(xs)
        print(f"   {name:<42} mean {m:8.2f} {unit:<5} 95% interval {lo:8.2f} to {hi:8.2f}"
              f"   (min {min(xs):.2f}, max {max(xs):.2f})")
    texts = {r["text"] for r in rows}
    print(f"   distinct answers across runs: {len(texts)}")


def main(argv):
    if len(argv) > 1 and argv[1] == "live":
        extra = {"cache_prompt": False} if "--no-prompt-cache" in argv else None
        args = [a for a in argv if a != "--no-prompt-cache"]
        rows = live(args[2], args[3], args[4] if len(args) > 4 else "run8_live.jsonl", extra)
        report(rows, "live run")
    else:
        rows = [json.loads(line) for line in RECORDED.read_text(encoding="utf-8").splitlines() if line.strip()]
        report(rows, "recorded run, Q4_K_M, prompt cache off (expected/recorded/run8_q4_k_m_nocache.jsonl)")


if __name__ == "__main__":
    main(sys.argv)
