"""Serving simulator for chapter 9 (Volume III): one device, one model, many requests.

Time is in milliseconds. A decode step for a batch of b sequences costs a + c*b; a prefill costs tp per prompt
token (prompts of one admission are processed together). The default costs are fitted to llama-batched-bench on
the author's PC (see recorded/), so the simulated device behaves like that CPU; the mechanisms, not the numbers,
are what transfer to a GPU server.

Two schedulers:
  static     request-level batching: when the device is free, take up to B waiting requests, prefill them,
             decode until the longest is done; every request is returned when its batch ends, and the batch
             keeps its starting size (finished sequences are padding).
  continuous iteration-level scheduling (Orca): at every step, finished requests leave and waiting requests
             join; a step that admits requests first runs their prefill, which stalls the running decodes.

Key-value memory (in tokens, blocks of BLOCK tokens):
  contiguous each admitted request reserves prompt + max_new tokens up front (rounded up to blocks);
  paged      blocks are taken as tokens are written; when a step needs a block and none is free, the most
             recently admitted request is preempted (its blocks freed) and requeued at the head, to be
             prefilled again over its prompt and the tokens it had already written (recomputation).
Prefix caching: the first `shared` prompt tokens are common to all requests; with caching their blocks are held
once and they are not prefilled again.
"""
from dataclasses import dataclass, field
import math

import numpy as np

BLOCK = 16


@dataclass
class Cost:
    a: float = 28.6      # ms per decode step, fixed part
    c: float = 6.9       # ms per decode step, per sequence
    tp: float = 5.2      # ms per prompt token

    def step(self, b):
        return self.a + self.c * b


@dataclass
class Req:
    i: int
    arrival: float
    prompt: int
    out: int
    first: float = math.nan
    done: float = math.nan
    written: int = 0
    admitted_at: float = math.nan
    preempted: int = 0
    blocks: int = 0


def workload(n, rate_per_s, seed, prompt=(64, 256), out=(16, 256)):
    """n requests with Poisson arrivals at rate_per_s, uniform prompt and output lengths (inclusive)."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(1000.0 / rate_per_s, n))
    p = rng.integers(prompt[0], prompt[1] + 1, n)
    o = rng.integers(out[0], out[1] + 1, n)
    return [Req(i, float(t[i]), int(p[i]), int(o[i])) for i in range(n)]


def blocks(tokens):
    return -(-tokens // BLOCK)


@dataclass
class Result:
    reqs: list
    end: float
    area: float                       # integral of the number of requests in the system over time (ms)
    peak_running: int = 0
    preemptions: int = 0
    prefill_tokens: int = 0
    steps: int = 0
    log: list = field(default_factory=list)


def simulate(reqs, sched="continuous", B=16, mem_tokens=None, memory="paged", max_new=256, shared=0,
             prefix_cache=False, cost=Cost()):
    reqs = [Req(r.i, r.arrival, r.prompt, r.out) for r in reqs]
    pending = sorted(reqs, key=lambda r: r.arrival)
    waiting, running = [], []
    t, k = 0.0, 0
    cap = math.inf if mem_tokens is None else blocks(mem_tokens)
    used = 0
    res = Result(reqs, 0.0, 0.0)
    shared_blocks = blocks(shared) if (prefix_cache and shared) else 0
    shared_held = False
    last_t, in_sys = 0.0, 0

    def advance(new_t):
        """Move the clock to new_t, admitting arrivals to the queue at their own times (for the area)."""
        nonlocal t, last_t, k, in_sys
        while k < len(pending) and pending[k].arrival <= new_t:
            res.area += in_sys * (pending[k].arrival - last_t)
            last_t = pending[k].arrival
            in_sys += 1
            waiting.append(pending[k])
            k += 1
        res.area += in_sys * (new_t - last_t)
        last_t = t = max(new_t, t)

    def own_tokens(r):
        """Tokens of r's cache that are not in the shared prefix blocks."""
        return r.prompt + r.written - (shared if shared_blocks else 0)

    def need(r):
        if memory == "contiguous":
            return blocks(r.prompt + max_new - (shared if shared_blocks else 0))
        return blocks(own_tokens(r) + 1)

    def finish(r, when):
        nonlocal used, in_sys
        r.done = when
        used -= r.blocks
        r.blocks = 0
        in_sys -= 1

    while k < len(pending) or waiting or running:
        if not waiting and not running:
            advance(pending[k].arrival)
            continue
        if sched == "static":
            if not waiting:
                advance(pending[k].arrival)
                continue
            batch = []
            while waiting and len(batch) < B:
                r = waiting[0]
                extra = shared_blocks if (shared_blocks and not shared_held) else 0
                if used + extra + need(r) > cap:
                    break
                if extra:
                    used += extra
                    shared_held = True
                r.blocks = need(r) if memory == "contiguous" else blocks(own_tokens(r) + 1)
                used += r.blocks
                batch.append(waiting.pop(0))
            if not batch:
                raise RuntimeError("a single request does not fit in memory")
            pf = sum(r.prompt - (shared if (prefix_cache and shared) else 0) for r in batch)
            res.prefill_tokens += pf
            advance(t + cost.tp * pf)
            for r in batch:
                r.first, r.written = t, 1
            b0 = len(batch)
            res.peak_running = max(res.peak_running, b0)
            steps = max(r.out for r in batch) - 1
            for _ in range(steps):
                advance(t + cost.step(b0))
                res.steps += 1
                for r in batch:
                    if r.written < r.out:
                        r.written += 1
                        if memory == "paged" and blocks(own_tokens(r)) > r.blocks:
                            used += 1
                            r.blocks += 1
            for r in batch:
                finish(r, t)
            if shared_held and not running and not waiting:
                used -= shared_blocks
                shared_held = False
            continue
        # continuous batching
        admitted = []
        while waiting and len(running) + len(admitted) < B:
            r = waiting[0]
            extra = shared_blocks if (shared_blocks and not shared_held) else 0
            if used + extra + need(r) > cap:
                break
            if extra:
                used += extra
                shared_held = True
            r.blocks = need(r)
            used += r.blocks
            admitted.append(waiting.pop(0))
        if admitted:
            pf = 0
            for r in admitted:
                ctx = r.prompt + r.written       # a preempted request is prefilled again over what it had written
                pf += ctx - (shared if (prefix_cache and shared) else 0)
            res.prefill_tokens += pf
            advance(t + cost.tp * pf)
            for r in admitted:
                r.admitted_at = t
                if math.isnan(r.first):
                    r.first = t
                    r.written = 1
                running.append(r)
                if r.written >= r.out:
                    running.remove(r)
                    finish(r, t)
            res.peak_running = max(res.peak_running, len(running))
            continue
        if not running:
            if k < len(pending):
                advance(pending[k].arrival)
                continue
            raise RuntimeError("waiting requests can never be admitted")
        # paged memory: every running sequence that crosses a block boundary needs one more block
        if memory == "paged":
            while True:
                grow = [r for r in running if blocks(own_tokens(r) + 1) > r.blocks]
                if used + len(grow) <= cap:
                    break
                victim = max(running, key=lambda r: (r.admitted_at, r.i))
                running.remove(victim)
                used -= victim.blocks
                victim.blocks = 0
                victim.preempted += 1
                res.preemptions += 1
                waiting.insert(0, victim)
            for r in grow:
                r.blocks += 1
                used += 1
        advance(t + cost.step(len(running)))
        res.steps += 1
        for r in list(running):
            r.written += 1
            if r.written >= r.out:
                running.remove(r)
                finish(r, t)
        if shared_held and not running and not waiting:
            used -= shared_blocks
            shared_held = False
    res.end = t
    return res


def metrics(res, slo_ttft=None, slo_tpot=None, warm=0):
    rs = [r for r in res.reqs[warm:]]
    ttft = np.array([r.first - r.arrival for r in rs])
    e2e = np.array([r.done - r.arrival for r in rs])
    tpot = np.array([(r.done - r.first) / (r.out - 1) if r.out > 1 else 0.0 for r in rs])
    toks = sum(r.out for r in res.reqs)
    span = res.end - res.reqs[0].arrival
    m = {"n": len(rs), "ttft50": float(np.percentile(ttft, 50)), "ttft99": float(np.percentile(ttft, 99)),
         "tpot50": float(np.percentile(tpot, 50)), "tpot99": float(np.percentile(tpot, 99)),
         "e2e_mean": float(e2e.mean()), "tok_per_s": 1000.0 * toks / span, "span_s": span / 1000.0}
    if slo_ttft is not None:
        ok = (ttft <= slo_ttft) & (tpot <= slo_tpot)
        m["attain"] = float(ok.mean())
        m["good_per_s"] = 1000.0 * ok.sum() / span
    return m


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    """Keys and values for one token across all layers."""
    return 2 * layers * kv_heads * head_dim * bytes_per
