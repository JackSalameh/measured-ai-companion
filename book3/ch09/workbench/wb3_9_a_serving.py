"""WB3.9-a Serving simulator (chapter 9, Volume III).

Part 0  the device: decode-step and prefill costs fitted to llama-batched-bench on the author's PC (recorded/).
Part 1  metrics from a five-request trace: TTFT, TPOT, end-to-end latency, throughput, SLO attainment.
Part 2  static (request-level) against continuous (iteration-level) batching over a sweep of arrival rates;
        goodput = the highest rate whose SLO attainment is at least 90% (DistServe's definition).
Part 3  Little's law on every run: time-average number in the system = arrival rate x mean time in the system.
Part 4  key-value memory: bytes per token, contiguous reservation against paged blocks under one budget.
Part 5  prefix caching: a 64-token system prompt shared by every request.
Seeds 9001 onward. Run: python wb3_9_a_serving.py (about 1 min)."""
import glob
import json
import pathlib

import numpy as np

import serve9 as sv

HERE = pathlib.Path(__file__).resolve().parent
SLO_TTFT, SLO_TPOT, GOAL = 2000.0, 200.0, 0.90
WORK = dict(prompt=(32, 128), out=(16, 128))
N = 600


def fit_device():
    rows = [json.loads(l) for f in sorted(glob.glob(str(HERE / "recorded" / "bb_rep*.jsonl")))
            for l in open(f, encoding="utf-8") if l.strip()]
    pls = sorted({r["pl"] for r in rows})
    step = {pl: float(np.mean([r["t_tg"] / r["tg"] * 1000 for r in rows if r["pl"] == pl])) for pl in pls}
    tpt = float(np.mean([r["t_pp"] / (r["pl"] * r["pp"]) * 1000 for r in rows]))
    b = np.array(pls, float)
    s = np.array([step[p] for p in pls])
    c, a = np.polyfit(b, s, 1)
    return rows, step, sv.Cost(a=round(float(a), 1), c=round(float(c), 2), tp=round(tpt, 2)), pls


rows, step, COST, pls = fit_device()


def main():
    global little_err
    print("Part 0. Device: Qwen2.5-0.5B-Instruct Q8_0, llama.cpp build 13026, i7-7700HQ, 4 threads; "
          f"llama-batched-bench, prompt 128, generate 128, {len(rows) // len(pls)} repetitions")
    print(f"  {'batch':>6}{'decode step (ms)':>18}{'tokens/s':>10}{'fit a+c*b':>11}")
    for p in pls:
        sp = np.mean([r["speed_tg"] for r in rows if r["pl"] == p])
        print(f"  {p:>6}{step[p]:>18.1f}{sp:>10.1f}{COST.step(p):>11.1f}")
    print(f"  fitted: decode step = {COST.a} + {COST.c} x batch ms; prefill {COST.tp} ms per prompt token "
          f"({1000 / COST.tp:.0f} tokens/s)")

    print("\nPart 1. A five-request trace (ms): arrival, first token, done, output tokens")
    trace = [(0, 300, 2300, 41), (100, 900, 2900, 21), (200, 1500, 9500, 81), (300, 2600, 4600, 11), (400, 1100, 3100, 101)]
    ok = 0
    for i, (a, f, d, n) in enumerate(trace, 1):
        ttft, tpot = f - a, (d - f) / (n - 1)
        good = ttft <= SLO_TTFT and tpot <= SLO_TPOT
        ok += good
        print(f"  request {i}: TTFT {ttft:>5} ms, TPOT {tpot:>6.1f} ms, end-to-end {d - a:>5} ms, meets SLO: {'yes' if good else 'no'}")
    span = max(d for _, _, d, _ in trace) - min(a for a, _, _, _ in trace)
    print(f"  throughput {1000 * sum(n for *_, n in trace) / span:.1f} tokens/s over {span} ms; "
          f"SLO attainment {ok}/{len(trace)} (TTFT <= {SLO_TTFT:.0f} ms and TPOT <= {SLO_TPOT:.0f} ms)")

    print(f"\nPart 2. {N} requests, Poisson arrivals, prompt {WORK['prompt'][0]}-{WORK['prompt'][1]} and output "
          f"{WORK['out'][0]}-{WORK['out'][1]} tokens (uniform), at most 16 sequences; SLO TTFT <= {SLO_TTFT:.0f} ms, "
          f"TPOT <= {SLO_TPOT:.0f} ms")
    print(f"  {'rate/s':>7}{'scheduler':>12}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}"
          f"{'attain':>8}{'median10':>9}{'Little L':>10}{'lambda W':>10}")
    rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    good = {"static": 0.0, "continuous": 0.0}
    little_err = 0.0
    curve = {"static": [], "continuous": []}
    for lam in rates:
        w = sv.workload(N, lam, 9001, **WORK)
        for sc in ("static", "continuous"):
            r = sv.simulate(w, sc, B=16, cost=COST)
            m = sv.metrics(r, SLO_TTFT, SLO_TPOT)
            L = r.area / (r.end - 0.0)
            lamW = len(w) / r.end * np.mean([q.done - q.arrival for q in r.reqs])
            little_err = max(little_err, abs(L - lamW) / lamW)
            med = float(np.median([sv.metrics(sv.simulate(sv.workload(N, lam, sd, **WORK), sc, B=16, cost=COST),
                                              SLO_TTFT, SLO_TPOT)["attain"] for sd in range(9001, 9011)]))
            m["med10"] = med
            curve[sc].append((lam, m))
            if med >= GOAL:
                good[sc] = max(good[sc], lam)
            print(f"  {lam:>7.1f}{sc:>12}{m['tok_per_s']:>8.1f}{m['ttft50']:>10.0f}{m['ttft99']:>10.0f}{m['tpot50']:>10.0f}"
                  f"{m['tpot99']:>10.0f}{m['attain']:>8.3f}{med:>9.3f}{L:>10.2f}{lamW:>10.2f}")
    print(f"  goodput (highest rate on the grid whose median attainment over seeds 9001-9010 is >= {GOAL:.2f}): static {good['static']:.1f}, "
          f"continuous {good['continuous']:.1f} requests/s")
    sat = {sc: max(m["tok_per_s"] for _, m in curve[sc]) for sc in curve}
    print(f"  highest throughput on the grid: static {sat['static']:.1f}, continuous {sat['continuous']:.1f} tokens/s")

    print(f"\nPart 3. Little's law: largest relative gap between L and lambda W over the {2 * len(rates)} runs: {little_err:.1e}")
    lam = 0.6
    w = sv.workload(N, lam, 9001, **WORK)
    r = sv.simulate(w, "continuous", B=16, cost=COST)
    Wm = np.mean([q.done - q.arrival for q in r.reqs]) / 1000
    print(f"  at {lam} requests/s (continuous): measured rate {len(w) / r.end * 1000:.3f}/s, mean time in system "
          f"{Wm:.2f} s, so L = {len(w) / r.end * 1000 * Wm:.2f} requests in the system on average")

    print("\nPart 4. Key-value memory per token (16-bit keys and values)")
    for name, Lr, kvh, hd in (("Qwen2.5-0.5B", 24, 2, 64), ("OPT-13B (vLLM paper)", 40, 40, 128)):
        bpt = sv.kv_bytes_per_token(Lr, kvh, hd)
        print(f"  {name:<36}{bpt:>9,} bytes per token; a 2,048-token request holds {bpt * 2048 / 2**20:,.1f} MiB")
    MEM = 4096
    lam = 0.6
    w = sv.workload(N, lam, 9001, **WORK)
    print(f"  budget {MEM:,} tokens of cache ({MEM * 12288 / 2**20:.0f} MiB for Qwen2.5-0.5B), blocks of {sv.BLOCK} tokens, "
          f"{lam} requests/s, continuous batching, at most 16 sequences")
    print(f"  {'memory':<28}{'peak running':>13}{'tok/s':>8}{'TTFT p99':>10}{'TPOT p99':>10}{'attain':>8}{'preempt':>9}")
    for label, mem, mx in (("contiguous, reserve 2,048", "contiguous", 2048), ("contiguous, reserve 512", "contiguous", 512),
                           ("contiguous, reserve 128", "contiguous", 128), ("paged", "paged", 2048)):
        r = sv.simulate(w, "continuous", B=16, mem_tokens=MEM, memory=mem, max_new=mx, cost=COST)
        m = sv.metrics(r, SLO_TTFT, SLO_TPOT)
        print(f"  {label:<28}{r.peak_running:>13}{m['tok_per_s']:>8.1f}{m['ttft99']:>10.0f}{m['tpot99']:>10.0f}"
              f"{m['attain']:>8.3f}{r.preemptions:>9}")
    MEM2 = 1024
    print(f"  tighter budget {MEM2:,} tokens:")
    for label, mem, mx in (("contiguous, reserve 128", "contiguous", 128), ("paged", "paged", 2048)):
        r = sv.simulate(w, "continuous", B=16, mem_tokens=MEM2, memory=mem, max_new=mx, cost=COST)
        m = sv.metrics(r, SLO_TTFT, SLO_TPOT)
        print(f"  {label:<28}{r.peak_running:>13}{m['tok_per_s']:>8.1f}{m['ttft99']:>10.0f}{m['tpot99']:>10.0f}"
              f"{m['attain']:>8.3f}{r.preemptions:>9}")
    print(f"  tighter budget over ten workload seeds (9001-9010):")
    att = {}
    for label, mem, mx in (("contiguous, reserve 128", "contiguous", 128), ("paged", "paged", 2048)):
        runs = [sv.simulate(sv.workload(N, lam, sd, **WORK), "continuous", B=16, mem_tokens=MEM2, memory=mem,
                            max_new=mx, cost=COST) for sd in range(9001, 9011)]
        a = [sv.metrics(r, SLO_TTFT, SLO_TPOT)["attain"] for r in runs]
        pre = [r.preemptions for r in runs]
        att[label] = a
        print(f"  {label:<28} attainment median {np.median(a):.3f} (range {min(a):.3f} to {max(a):.3f}); "
              f"preemptions {min(pre)} to {max(pre)}")
    wins = sum(p_ > c_ for p_, c_ in zip(att["paged"], att["contiguous, reserve 128"]))
    print(f"  paged above contiguous on {wins} of 10 seeds")

    print("\nPart 5. Prefix caching: every prompt starts with the same 64-token system prompt (own part 32-128 tokens; prompts "
          "96-192, outputs 16-128, seed 9002, medians over seeds 9002-9011). Every request, the first included, finds the prefix "
          "cached (no eviction, no memory limit): an upper bound on the saving")
    W5 = dict(prompt=(96, 192), out=(16, 128))
    print(f"  {'rate/s':>7}{'cache':>7}{'prefill tokens':>16}{'TTFT p50':>10}{'TTFT p99':>10}{'attain':>8}{'median10':>9}")
    pc_good = {False: 0.0, True: 0.0}
    for lam in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        w = sv.workload(N, lam, 9002, **W5)
        for pc in (False, True):
            r = sv.simulate(w, "continuous", B=16, shared=64, prefix_cache=pc, cost=COST)
            m = sv.metrics(r, SLO_TTFT, SLO_TPOT)
            med = float(np.median([sv.metrics(sv.simulate(sv.workload(N, lam, sd, **W5), "continuous", B=16, shared=64,
                                                          prefix_cache=pc, cost=COST), SLO_TTFT, SLO_TPOT)["attain"]
                                   for sd in range(9002, 9012)]))
            if med >= GOAL:
                pc_good[pc] = max(pc_good[pc], lam)
            print(f"  {lam:>7.1f}{'on' if pc else 'off':>7}{r.prefill_tokens:>16,}{m['ttft50']:>10.0f}{m['ttft99']:>10.0f}"
                  f"{m['attain']:>8.3f}{med:>9.3f}")
    print(f"  goodput (median over seeds 9002-9011): without cache {pc_good[False]:.1f}, with cache {pc_good[True]:.1f} requests/s")


if __name__ == "__main__":
    main()
