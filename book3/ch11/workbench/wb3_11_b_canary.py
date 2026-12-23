"""WB3.11-b  Canary simulator (chapter 11, Volume III).

Part 1  Peeking. An A/A test (no difference) watched at every look with a fixed-horizon z test rejects far more
        often than 5%. The mixture sequential test (mSPRT) can be watched at every look.
Part 2  Canary shares. A candidate that raises the wrong-routing rate from 2% to 3%, on 2,000 tickets a day for
        14 days, at canary shares from 1% to 50%: how often and how fast it is caught, and how many extra wrong
        routings the canary serves before it is stopped.
Part 3  Silent change. A provider changes the model behind an unchanged name; the desk-override rate moves from
        4% to 4.5%, 5% or 6%. A daily 3-sigma p-chart against a CUSUM tuned to the same false-alarm budget.
"""
import math

import numpy as np
from scipy.stats import binom

import canary11 as c

SEED = 2111
RUNS = 4000
RUNS1 = 20000                  # part 1 estimates rates near 5%, so it uses more runs
TAU = 0.01                     # mixing standard deviation: effects of about one percentage point are expected


def part1(rng):
    looks, per = 50, 200
    r = c.simulate(0.05, 0.05, per, per, looks, RUNS1, rng, TAU)
    rates = {k: float(np.mean(v >= 0)) for k, v in r.items()}
    # Type I of the peeking test against the number of looks (same per-look size, horizon grows with looks)
    curve = {}
    for L in (1, 2, 5, 10, 25, 50):
        rr = c.simulate(0.05, 0.05, per, per, L, RUNS1, rng, TAU)
        curve[L] = float(np.mean(rr["peek"] >= 0))
    return {"looks": looks, "per": per, "rates": rates, "curve": curve}


def part2(rng):
    T, days, p0, p1 = 2000, 14, 0.02, 0.03
    rows = []
    for s in (0.01, 0.05, 0.10, 0.25, 0.50):
        n1 = round(T * s)
        n0 = T - n1
        bad = c.simulate(p0, p1, n0, n1, days, RUNS, rng, TAU)
        null = c.simulate(p0, p0, n0, n1, days, RUNS, rng, TAU)
        stop = bad["msprt_up"]
        caught = stop >= 0
        days_exposed = np.where(caught, stop + 1, days)
        extra = n1 * (p1 - p0) * days_exposed
        rows.append({"share": s, "canary_per_day": n1, "canary_total": n1 * days,
                     "caught": float(np.mean(caught)),
                     "median_day": float(np.median(stop[caught] + 1)) if caught.any() else float("nan"),
                     "fixed_power": float(np.mean(bad["fixed"] >= 0)),
                     "extra_wrong": float(np.mean(extra)),
                     "null_stop": float(np.mean(null["msprt_up"] >= 0))})
    return {"T": T, "days": days, "p0": p0, "p1": p1, "rows": rows}


def pchart(p0, p1, n):
    ucl = c.pchart_ucl(p0, n)
    xmax = math.floor(ucl * n)               # alarm when the count exceeds xmax
    a0 = float(binom.sf(xmax, n, p0))
    a1 = float(binom.sf(xmax, n, p1))
    return ucl, xmax, 1 / a0, 1 / a1


def arl0_cusum(h, n, p0, p1, rng, runs=1000, horizon=4000):
    counts = rng.binomial(n, p0, size=(runs, horizon))
    a = c.cusum_alarms_matrix(counts, n, p0, p1, h)
    a = np.where(a < 0, horizon, a + 1)       # censored runs count as the horizon (a lower bound)
    return float(np.mean(a)), float(np.mean(a == horizon))


def part3(rng):
    n, p0, design = 2000, 0.04, 0.05
    ucl, xmax, arl0_p, _ = pchart(p0, design, n)
    target = 365.0
    lo, hi = 0.5, 10.0                        # bisection on h for an in-control mean run length of one year
    for _ in range(18):
        mid = (lo + hi) / 2
        m, _ = arl0_cusum(mid, n, p0, design, np.random.default_rng(SEED + 7))
        lo, hi = (mid, hi) if m < target else (lo, mid)
    h = round(hi, 3)
    arl0_c, cens = arl0_cusum(h, n, p0, design, np.random.default_rng(SEED + 8), runs=2000)
    # p-chart with its limit lowered to the same one-year budget (one-sided, exact binomial)
    xs = next(x for x in range(int(p0 * n), n) if 1 / binom.sf(x, n, p0) >= target)
    arl0_ps = float(1 / binom.sf(xs, n, p0))
    rows = []
    for p1 in (0.045, 0.05, 0.06):
        counts = rng.binomial(n, p1, size=(RUNS, 400))
        a = c.cusum_alarms_matrix(counts, n, p0, design, h)
        delay_c = float(np.mean(np.where(a < 0, 400, a + 1)))
        rows.append({"p1": p1, "pchart3": 1 / float(binom.sf(xmax, n, p1)),
                     "pchart_year": 1 / float(binom.sf(xs, n, p1)), "cusum": delay_c})
    return {"n": n, "p0": p0, "design": design, "ucl": ucl, "xmax": xmax, "arl0_p": arl0_p, "h": h,
            "arl0_c": arl0_c, "cens": cens, "xs": xs, "arl0_ps": arl0_ps, "rows": rows}


def main():
    rng = np.random.default_rng(SEED)
    r1 = part1(rng)
    print(f"Part 1  A/A test, p = 0.05 in both arms, {r1['per']} tickets per arm per look, {r1['looks']} looks, "
          f"{RUNS1} runs")
    for k, lab in (("fixed", "fixed horizon, one look at the end"), ("peek", "z test at every look"),
                   ("msprt", "mSPRT at every look (two-sided)")):
        print(f"  {lab:38s} false rejection rate {r1['rates'][k]:.4f}")
    print("  z test at every look, by number of looks: " +
          ", ".join(f"{L}: {v:.4f}" for L, v in r1["curve"].items()))

    r2 = part2(rng)
    print(f"\nPart 2  Canary: wrong routing {r2['p0']} -> {r2['p1']}, {r2['T']} tickets a day, {r2['days']} daily looks, "
          f"mSPRT one-sided (stop when the candidate is worse), tau {TAU}")
    print("  share  canary/day  caught  median day  fixed-horizon power  extra wrong routings  A/A false stop")
    for r in r2["rows"]:
        print(f"  {r['share']:5.2f}  {r['canary_per_day']:10d}  {r['caught']:6.4f}  {("never" if r["median_day"] != r["median_day"] else f"{r['median_day']:.1f}"):>10s}  "
              f"{r['fixed_power']:19.4f}  {r['extra_wrong']:20.2f}  {r['null_stop']:14.4f}")

    r3 = part3(rng)
    print(f"\nPart 3  Silent change: desk overrides {r3['p0']} per ticket, {r3['n']} tickets a day")
    print(f"  p-chart 3 sigma: limit {r3['ucl']:.5f} (alarm above {r3['xmax']} of {r3['n']}); "
          f"in-control mean run length {r3['arl0_p']:.0f} days")
    print(f"  p-chart at a one-year budget: alarm above {r3['xs']}; in-control mean run length {r3['arl0_ps']:.0f} days")
    print(f"  CUSUM designed for {r3['design']}: h = {r3['h']}; in-control mean run length {r3['arl0_c']:.0f} days "
          f"(censored share {r3['cens']:.4f})")
    print("  new rate   p-chart 3 sigma   p-chart one-year   CUSUM   (mean days to alarm)")
    for r in r3["rows"]:
        print(f"  {r['p1']:8.3f}   {r['pchart3']:15.1f}   {r['pchart_year']:16.1f}   {r['cusum']:5.1f}")
    return r1, r2, r3


if __name__ == "__main__":
    main()
