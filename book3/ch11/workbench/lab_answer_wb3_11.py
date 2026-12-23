"""Lab answer, WB3.11-b: the smallest canary share that catches the 2% -> 3% candidate in at least 80% of runs
within 14 daily looks, for three mixing widths of the mSPRT and for a single fixed-horizon test on day 14."""
import numpy as np

import canary11 as c

SEED = 2112
RUNS = 4000
SHARES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def main():
    T, days, p0, p1 = 2000, 14, 0.02, 0.03
    rng = np.random.default_rng(SEED)
    res = {}
    for tau in (0.005, 0.01, 0.02):
        row = {}
        for s in SHARES:
            n1 = round(T * s)
            r = c.simulate(p0, p1, T - n1, n1, days, RUNS, rng, tau)
            row[s] = (float(np.mean(r["msprt_up"] >= 0)), float(np.mean(r["fixed"] >= 0)))
        res[tau] = row
    print(f"Detection within {days} days, {p0} -> {p1}, {T} tickets a day, {RUNS} runs")
    print("  share   " + "   ".join(f"mSPRT tau {t}" for t in res) + "   fixed horizon (tau 0.01 runs)")
    for s in SHARES:
        print(f"  {s:5.2f}   " + "   ".join(f"{res[t][s][0]:14.4f}" for t in res) + f"   {res[0.01][s][1]:12.4f}")
    first = {t: next((s for s in SHARES if res[t][s][0] >= 0.8), None) for t in res}
    first_fixed = next((s for s in SHARES if res[0.01][s][1] >= 0.8), None)
    print("  smallest share with detection >= 0.80: " +
          ", ".join(f"tau {t}: {first[t]}" for t in res) + f", fixed horizon: {first_fixed}")
    return res, first, first_fixed


if __name__ == "__main__":
    main()
