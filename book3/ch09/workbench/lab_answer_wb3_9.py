"""Lab answer, WB3.9 (chapter 9, Volume III): chunked prefill with a token budget per iteration.

Each iteration first gives one token to every running sequence that is decoding, then spends what is left of a
token budget on prefill chunks of the admitted requests, oldest first. An iteration with d decodes and k prefill
tokens costs tp*k + (a + c*d) on the fitted device (a + c*d only when d > 0). A request's first token comes when
its last prefill chunk is done. A second, hypothetical device runs a mixed iteration in max(tp*k, a + c*d)
instead of the sum, as when decode is limited by memory reads and the prefill tokens use idle arithmetic (the
situation Sarathi-Serve exploits on GPUs); it is an assumption, not a measurement. Without a budget the scheduler is the one of WB3.9-a (whole prefills that stall
the decodes). Run: python lab_answer_wb3_9.py (about 10 s)."""
import math

import numpy as np

import serve9 as sv
import wb3_9_a_serving as A


def chunked(reqs, budget, B=16, cost=A.COST, overlap=False):
    pend = sorted([sv.Req(r.i, r.arrival, r.prompt, r.out) for r in reqs], key=lambda r: r.arrival)
    k, t, waiting, active = 0, 0.0, [], []         # active: admitted, each with prefilled count
    pre = {}
    while k < len(pend) or waiting or active:
        while k < len(pend) and pend[k].arrival <= t:
            waiting.append(pend[k])
            k += 1
        while waiting and len(active) < B:
            r = waiting.pop(0)
            pre[r.i] = 0
            active.append(r)
        if not active:
            t = pend[k].arrival
            continue
        dec = [r for r in active if pre[r.i] >= r.prompt]
        left = budget - len(dec)
        chunk = 0
        for r in active:
            if pre[r.i] < r.prompt and left > 0:
                take = min(left, r.prompt - pre[r.i])
                pre[r.i] += take
                left -= take
                chunk += take
        dstep = cost.step(len(dec)) if dec else 0.0
        t += max(cost.tp * chunk, dstep) if overlap else cost.tp * chunk + dstep
        for r in dec:
            r.written += 1
        for r in active:
            if pre[r.i] >= r.prompt and math.isnan(r.first):
                r.first, r.written = t, 1
        for r in list(active):
            if r.written >= r.out:
                r.done = t
                active.remove(r)
    res = sv.Result(pend, t, 0.0)
    return res


print("Lab: chunked prefill (token budget per iteration) against whole prefills, continuous batching, "
      "seed 9001, SLO TTFT <= 2000 ms and TPOT <= 200 ms")
print(f"  {'rate/s':>7}{'scheduler':>22}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}{'attain':>8}{'median10':>9}")
for lam in (0.6, 0.8):
    w = A.sv.workload(A.N, lam, 9001, **A.WORK)
    for label, fn in [("whole prefill", lambda ww: sv.simulate(ww, "continuous", B=16, cost=A.COST))] + \
            [(f"chunked, budget {b}", (lambda b: lambda ww: chunked(ww, b))(b)) for b in (64, 128, 256)] + \
            [(f"overlap, budget {b}", (lambda b: lambda ww: chunked(ww, b, overlap=True))(b)) for b in (64, 128, 256)]:
        m = sv.metrics(fn(w), A.SLO_TTFT, A.SLO_TPOT)
        med = float(np.median([sv.metrics(fn(sv.workload(A.N, lam, sd, **A.WORK)), A.SLO_TTFT, A.SLO_TPOT)["attain"]
                               for sd in range(9001, 9011)]))
        print(f"  {lam:>7.1f}{label:>22}{m['ttft50']:>10.0f}{m['ttft99']:>10.0f}{m['tpot50']:>10.0f}{m['tpot99']:>10.0f}"
              f"{m['attain']:>8.3f}{med:>9.3f}")
