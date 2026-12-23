"""WB3.17-a: TCO Monte Carlo for P1, API against self-hosting; break-even volume with an interval; the assumption
that moves the decision most (rank correlation with the cost difference)."""
import csv
import pathlib

import tco17 as t

H = pathlib.Path(__file__).resolve().parent
N = 20000


def main():
    xs = t.sample(N)
    api = [t.api_cost(x) for x in xs]
    slf = [t.self_cost(x) for x in xs]
    diff = [b - a for a, b in zip(api, slf)]                      # self-hosted minus API; negative favors self-hosting
    be = [t.break_even(x) for x in xs]
    q = lambda v: (t.quantile(v, 0.05), t.quantile(v, 0.5), t.quantile(v, 0.95))  # noqa: E731
    print(f"WB3.17-a  TCO Monte Carlo, {N} draws, seed 1701 (USD per month)")
    print("  API option:         median {1:,.0f}; 90% interval {0:,.0f} to {2:,.0f}".format(*q(api)))
    print("  self-hosted option: median {1:,.0f}; 90% interval {0:,.0f} to {2:,.0f}".format(*q(slf)))
    print("  self minus API:     median {1:,.0f}; 90% interval {0:,.0f} to {2:,.0f}".format(*q(diff)))
    print(f"  share of draws where self-hosting is cheaper: {sum(d < 0 for d in diff) / N:.3f} "
          f"({sum(d < 0 for d in diff)} draws; smallest difference {min(diff):,.0f})")
    fmt = lambda v: "never" if v == float("inf") else f"{v:,.0f}"  # noqa: E731
    lo, me, hi = q(be)
    print(f"  break-even volume (requests a month): median {fmt(me)}; 90% interval {fmt(lo)} to {fmt(hi)}; "
          f"never reached in {sum(b == float('inf') for b in be) / N:.3f} of draws")
    fin = [b for b in be if b != float("inf")]
    print(f"  break-even where it exists ({len(fin)} draws): 5th percentile {t.quantile(fin, 0.05):,.0f}; "
          f"median {t.quantile(fin, 0.5):,.0f}; smallest {min(fin):,.0f}")
    ft = [t.first_touch(x) for x in xs]
    rev = sum(f < b for f, b in zip(ft, be))
    print(f"  draws where the lines first touch below the break-even and part again at the next server: {rev}")
    print(f"  parts (medians): API model calls {t.quantile([x['volume'] * t.per_request_api(x) for x in xs], 0.5):,.0f}; "
          f"API staff {t.quantile([x['api_hours'] * x['rate'] for x in xs], 0.5):,.0f}; "
          f"self-hosted staff {t.quantile([x['ops_hours'] * x['rate'] for x in xs], 0.5):,.0f}")
    print(f"  API cost per request: median {t.quantile([t.per_request_api(x) for x in xs], 0.5):.4f}")
    print("  rank correlation of each assumption with the difference (self minus API):")
    rows = sorted(((t.spearman([x[k] for x in xs], diff), k) for k in t.ASSUME), key=lambda r: -abs(r[0]))
    for rho, k in rows:
        print(f"    {t.ASSUME[k][2]:40s} {rho:+.3f}")
    for mult in (10, 30):
        d2 = [t.self_cost(x, x["volume"] * mult) - t.api_cost(x, x["volume"] * mult) for x in xs]
        print(f"  at {mult} times the volume: self minus API median {t.quantile(d2, 0.5):,.0f}; "
              f"self-hosting cheaper in {sum(d < 0 for d in d2) / N:.3f} of draws")
    small = [x["volume"] * x["calls"] * (x["tok_in"] * 0.10 + x["tok_out"] * 0.50) * x["price_f"] / 1e6
             + x["api_hours"] * x["rate"] for x in xs]
    print(f"  API option at small-tier prices (0.10 and 0.50): median {t.quantile(small, 0.5):,.0f}; "
          f"model calls alone median {t.quantile([s - x['api_hours'] * x['rate'] for s, x in zip(small, xs)], 0.5):,.0f}")
    with open(H / "out_draws.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(t.ASSUME) + ["api", "self", "break_even"])
        for x, a, s, b in zip(xs, api, slf, be):
            w.writerow([f"{x[k]:.10g}" for k in t.ASSUME] + [f"{a:.10g}", f"{s:.10g}", f"{b:.10g}"])


if __name__ == "__main__":
    main()
