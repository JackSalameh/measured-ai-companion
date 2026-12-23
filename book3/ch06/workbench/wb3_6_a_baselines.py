"""WB3.6-a Forecast baselines.

Part 1: five classical forecasters (naive, seasonal naive, additive Holt-Winters, a linear autoregression on
24 lags, boosted stumps on 24 lags and the hour) on 12 seeded hourly series (seed 6101), rolling origin,
horizon 24, 10 origins scored, MASE with seasonal-naive scaling and 80% empirical intervals.
Part 2: picking one method per series on the calibration origins (honest) or on the scored origins (a
selection leak).
Part 3 (P2 milestone): one-hour-ahead forecasts of the bearing-1 RMS of the IMS second test, 93 origins
scored, MASE with one-step naive scaling; scored separately before and after an onset found by a fixed rule.
Writes expected/baselines_syn.csv and expected/baselines_ims.csv for WB3.6-b and the MATLAB check.
Run: python wb3_6_a_baselines.py (about a minute)."""
import time

import numpy as np

import forecast6 as F


def table(sc, title):
    print(title)
    print(f"  {'method':<20}{'MASE':>8}{'rel. GM':>9}{'cover':>8}{'width':>8}")
    for m, v in sorted(sc.items(), key=lambda kv: kv[1]["mase"]):
        print(f"  {m:<20}{v['mase']:8.3f}{v.get('rel_gm', float('nan')):9.3f}{v['cov']:8.3f}{v['width']:8.3f}")


def main():
    S = F.make_series()
    print("Part 1: 12 series x 20 origins x 24 steps; origins", F.ORIGINS[0], "to", F.ORIGINS[-1], "step", F.STEP)
    t0 = time.time()
    rows = F.rolling(S, F.SYN_METHODS, F.ORIGINS, F.H)
    F.add_intervals(rows, S, F.N_CAL)
    print(f"  forecasts made in {time.time() - t0:.1f} s")
    print("  protocol problems:", F.check_protocol([r for r in rows if "lo" in r], S, F.ORIGINS[F.N_CAL:], F.H) or "none")
    F.write_csv(rows, F.HERE / "expected" / "baselines_syn.csv")
    sc = F.score(rows, S, F.M)
    table(sc, "  all 12 series, 10 scored origins each")
    for fam in "STW":
        sub = {k: v for k, v in S.items() if k.startswith(fam)}
        table(F.score([r for r in rows if r["series"].startswith(fam)], sub, F.M), f"  family {fam}")
    for hz, lab in ((1, "one-step (hw)"), (F.H, "24-step (hw_h24)")):
        al = [float(F.hw_fit(y[:o], F.M, hz)[1][0]) for y in S.values() for o in F.ORIGINS[F.N_CAL:]]
        vals, cnt = np.unique(al, return_counts=True)
        print(f"  Holt-Winters alpha chosen on {lab} error, 120 fits:", ", ".join(f"{v:g} x{c}" for v, c in zip(vals, cnt)))

    print("\nPart 2: choosing one method per series, on the calibration origins (honest) or on the scored ones (leak)")
    per = {m: v["per_series"] for m, v in sc.items()}
    cal = [dict(r) for r in rows if r["origin"] < F.ORIGINS[F.N_CAL]]
    cal_mase = {}
    for r in cal:
        y = S[r["series"]]
        k = (r["method"], r["series"], r["origin"])
        cal_mase.setdefault(k, []).append(abs(y[r["origin"] + r["h"] - 1] - r["point"]))
    cal_by = {}
    for (m, s_, o), ae in cal_mase.items():
        scale = float(np.mean(np.abs(S[s_][F.M:o] - S[s_][:o - F.M])))
        cal_by.setdefault((m, s_), []).append(np.mean(ae) / scale)
    honest, leak, picks_h, picks_l = [], [], {}, {}
    for s_ in S:
        mh = min(F.SYN_METHODS, key=lambda m: np.mean(cal_by[(m, s_)]))
        ml = min(F.SYN_METHODS, key=lambda m: per[m][s_])
        honest.append(per[mh][s_]); leak.append(per[ml][s_])
        picks_h[mh] = picks_h.get(mh, 0) + 1; picks_l[ml] = picks_l.get(ml, 0) + 1
    best = min(F.SYN_METHODS, key=lambda m: sc[m]["mase"])
    print(f"  best single method ({best}): {sc[best]['mase']:.3f}")
    print(f"  per-series choice on calibration origins: MASE {np.mean(honest):.3f}; picks {dict(sorted(picks_h.items()))}")
    print(f"  per-series choice on the scored origins (leak): MASE {np.mean(leak):.3f}; picks {dict(sorted(picks_l.items()))}")
    print(f"  series where the two choices differ: {sum(1 for s_ in S if min(F.SYN_METHODS, key=lambda m: np.mean(cal_by[(m, s_)])) != min(F.SYN_METHODS, key=lambda m: per[m][s_]))} of 12")

    print("\nPart 3: IMS second test, bearing 1 RMS, 982 records, horizon 6 (one hour)")
    y, files = F.ims_series()
    I = {"b1": y}
    rows = F.rolling(I, F.IMS_METHODS, F.IMS_ORIGINS, F.IMS_H)
    F.add_intervals(rows, I, F.IMS_NCAL)
    F.write_csv(rows, F.HERE / "expected" / "baselines_ims.csv")
    scored = F.IMS_ORIGINS[F.IMS_NCAL:]
    print(f"  origins {F.IMS_ORIGINS[0]} to {F.IMS_ORIGINS[-1]}, {len(F.IMS_ORIGINS)} in all, first {F.IMS_NCAL} for intervals, "
          f"{len(scored)} scored ({files[scored[0]]} to {files[scored[-1]]})")
    table(F.score(rows, I, 1), "  all scored origins")
    k, thr = F.onset(y)
    print(f"  onset rule: first record whose previous 6 records average above {thr:.4f} (mean + 6 SD of records 0-299): record {k}, {files[k]}")
    early = [r for r in rows if r["origin"] < k]
    late = [r for r in rows if r["origin"] >= k]
    print(f"  scored origins before the onset: {sum(1 for o in scored if o < k)}; from the onset: {sum(1 for o in scored if o >= k)}")
    table(F.score(early, I, 1), f"  origins before record {k} (RMS {y[scored[0]:k].min():.4f} to {y[scored[0]:k].max():.4f})")
    table(F.score(late, I, 1), f"  origins from record {k} (RMS {y[k:].min():.4f} to {y[k:].max():.4f})")
    print(f"  RMS: first {y[0]:.4f}, last {y[-1]:.4f}, max {y.max():.4f} at record {int(np.argmax(y))}")


if __name__ == "__main__":
    main()
