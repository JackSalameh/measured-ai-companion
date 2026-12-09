"""ex8_recorded: the measurements made on the author's PC on 6 December 2026, read back from expected/recorded.

Machine: Intel Core i7-7700HQ (4 cores, 8 threads, 2.80 GHz), 16 GB memory, Windows 10, no GPU.
Runtime: llama.cpp release b13026 (commit 4f96610ea), prebuilt CPU build for Windows x64, 4 threads.
Model: Qwen2.5-0.5B-Instruct in two GGUF files from Qwen's own repository (Apache-2.0): Q8_0 and Q4_K_M.
This is a demonstration on one machine, not a benchmark of the model or the runtime.

1. llama-bench, 5 repetitions: prompt processing of 512 tokens (pp512) and generation of 128 tokens
   (tg128), in tokens per second (mean and standard deviation, as the tool reports them).
2. Bytes of weights read per second during generation if every weight is read once per token:
   file size x tg128 rate (an estimate; the runtime may read more or less than that).
3. llama-perplexity on the 618 synthetic P1 tickets (corpus8.txt), context 512.
4. The four harness runs (WB2.8-b): with and without llama-server's prompt cache, for each file.
"""
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REC = HERE / "expected" / "recorded"
sys.path.insert(0, str(HERE))
import wb2_8_b_harness as hb  # noqa: E402


def bench(name):
    rows = json.loads((REC / name).read_text(encoding="utf-8"))
    pp = next(r for r in rows if r["n_prompt"] > 0)
    tg = next(r for r in rows if r["n_gen"] > 0)
    return pp, tg


def main():
    print("ex8_recorded  Measurements on the author's PC, 6 Dec 2026 (llama.cpp b13026, 4 threads)")
    files = {"Q8_0": ("bench_q8.json", "ppl_q8_0.log", "q8_0"), "Q4_K_M": ("bench_q4.json", "ppl_q4_k_m.log", "q4_k_m")}
    print(f"   cpu: {bench('bench_q8.json')[0]['cpu_info']}; build {bench('bench_q8.json')[0]['build_commit']}")
    print("1  file     size (MB)   pp512 tok/s        tg128 tok/s")
    for k, (b, _, _) in files.items():
        pp, tg = bench(b)
        print(f"   {k:<8} {pp['model_size'] / 1e6:8.1f}   {pp['avg_ts']:7.2f} ± {pp['stddev_ts']:.2f}    {tg['avg_ts']:6.2f} ± {tg['stddev_ts']:.2f}")
    print("2  weights read per second during generation (file size x tg128):")
    for k, (b, _, _) in files.items():
        pp, tg = bench(b)
        print(f"   {k:<8} {pp['model_size'] * tg['avg_ts'] / 1e9:5.1f} GB/s")
    p8, t8 = bench("bench_q8.json")
    p4, t4 = bench("bench_q4.json")
    print(f"   ratios Q8_0/Q4_K_M: size {p8['model_size'] / p4['model_size']:.2f}, pp512 {p8['avg_ts'] / p4['avg_ts']:.2f},"
          f" tg128 {t8['avg_ts'] / t4['avg_ts']:.2f}")
    print("3  perplexity on corpus8.txt (11 chunks of 512 tokens):")
    for k, (_, ppl, _) in files.items():
        m = re.search(r"PPL = ([\d.]+) \+/- ([\d.]+)", (REC / ppl).read_text(encoding="utf-8"))
        print(f"   {k:<8} {m.group(1)} ± {m.group(2)}")
    nll = {}
    for k, (_, ppl, _) in files.items():
        cum = [float(v) for v in re.findall(r"\[\d+\]([\d.]+)", (REC / ppl).read_text(encoding="utf-8"))]
        logs = [i * math.log(c) for i, c in enumerate(cum, 1)]
        nll[k] = [logs[0]] + [logs[i] - logs[i - 1] for i in range(1, len(logs))]
    diff = [a - b for a, b in zip(nll["Q4_K_M"], nll["Q8_0"])]
    m, lo, hi = hb.t_interval(diff)
    worse = sum(d > 0 for d in diff)
    print(f"   paired by chunk (mean log-loss per chunk recovered from the running estimates, assuming equal tokens per chunk):")
    print(f"   Q4_K_M minus Q8_0: mean {m:.4f} nats [{lo:.4f}, {hi:.4f}]; Q4_K_M worse in {worse} of {len(diff)} chunks;"
          f" as a perplexity ratio {math.exp(m):.4f}")
    n = len(diff)
    # each running estimate P_k is printed to 4 decimals (error <= 0.00005) and exceeds 4, so ln P_k is off by
    # at most 0.00005 / 4; a chunk loss k ln P_k - (k-1) ln P_(k-1) by at most (2k - 1) times that
    bound = (2 * n - 1) * 0.00005 / 4.0
    print(f"   rounding of the printed estimates (4 decimals) moves a chunk's loss by at most {bound:.4f} nats and the"
          f" mean by at most {0.00005 / 4.0 * 2:.5f}")
    print("4  harness runs (WB2.8-b), 10 counted runs each:")
    for k, (_, _, tag) in files.items():
        for cache in ("cache", "nocache"):
            rows = [json.loads(x) for x in (REC / f"run8_{tag}_{cache}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            lat = hb.t_interval([r["latency_s"] for r in rows])
            pre = hb.t_interval([r["prefill_tok_s"] for r in rows])
            dec = hb.t_interval([r["decode_tok_s"] for r in rows])
            print(f"   {k:<8} prompt cache {'on ' if cache == 'cache' else 'off'}: prompt tokens processed {rows[0]['prompt_processed']},"
                  f" output tokens {rows[0]['output_tokens']}; latency {lat[0]:.2f} s [{lat[1]:.2f}, {lat[2]:.2f}];"
                  f" prompt phase {pre[0]:.1f} tok/s; generation {dec[0]:.1f} tok/s [{dec[1]:.1f}, {dec[2]:.1f}]")


if __name__ == "__main__":
    main()
