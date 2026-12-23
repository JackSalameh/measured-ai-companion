"""WB3.7-b Drift detection with a stated false-alarm rate, conformal intervals, and the facts of the report.

Part 1: CUSUM on the IMS bearing indicators. In-control mean and SD from records 0-149; records 150-299
held out to count false alarms; monitoring from record 300. The textbook design (k 0.5, h 5) against a
design whose h is set by a moving-block bootstrap of the reference values for one false alarm a week.
Part 2: a sliding two-sample Kolmogorov-Smirnov test against the same reference.
Part 3: split conformal intervals for the forecasts of chapter 6 (synthetic series and the bearing).
Part 4: the facts table that the grounded report must use (written to expected/facts7.json).
Run: python wb3_7_b_drift_report.py (about half a minute)."""
import json
import math

import numpy as np

import drift7 as D
import forecast6 as F

K = 0.5
WEEK = 7 * 24 * 6          # records in a week (one record every 10 minutes)


def when(f):
    y, mo, d, hh, mm, ss = f.split(".")
    return f"{hh}:{mm} on {int(d)} February {y}"


def main():
    C, files = D.ims()
    print(f"IMS test 2: {len(files)} records, {files[0]} to {files[-1]}; reference {D.REF_FIT}, check {D.REF_CHECK}, monitoring from {D.MONITOR}")
    z1 = D.standardize(C["rms_b1"])
    print(f"  bearing 1 RMS: reference mean {C['rms_b1'][:150].mean():.5f} g, SD {C['rms_b1'][:150].std(ddof=1):.5f} g; "
          f"lag-1 autocorrelation of the standardized reference {D.lag1(z1[:150]):.3f}")

    print("\nPart 1: one-sided CUSUM, k = 0.5")
    iid = D.iid_arl(K, [4, 5])
    print("  in-control ARL, independent normal values (simulation, 2,000 runs): " +
          "; ".join(f"h {h:g}: {v[0]:.1f}" for h, v in iid.items()) + "   (NIST table: 336 and 930)")
    hs = [4, 5, 8, 10, 12, 13, 14, 15, 16]
    bb = D.block_bootstrap_arl(z1[:150], K, hs)
    print("  in-control ARL, moving-block bootstrap of records 0-149 (blocks of 12, 2,000 runs, cap 20,000):")
    print("   " + "; ".join(f"h {h:g}: {v[0]:.0f}" + (f" ({100 * v[1]:.1f}% capped)" if v[1] > 0 else "") for h, v in bb.items()))
    h_week = min(h for h, v in bb.items() if v[0] >= WEEK)
    print(f"  smallest h on the grid with ARL >= one week ({WEEK} records): h = {h_week:g}")
    alarms = {}
    print(f"  {'indicator':<10}{'h':>4}{'alarms 150-299':>16}{'first alarm from 300':>22}   time")
    for key, x in C.items():
        z = D.standardize(x)
        for h in (5, h_week):
            a = D.cusum_alarms(z, K, h, D.REF_CHECK[0])
            chk = [t for t in a if t < D.REF_CHECK[1]]
            mon = [t for t in a if t >= D.MONITOR]
            alarms[(key, h)] = mon[0] if mon else None
            print(f"  {key:<10}{h:>4g}{len(chk):>16}{(mon[0] if mon else -1):>22}   {when(files[mon[0]]) if mon else 'none'}")
    k_on, thr = F.onset(C["rms_b1"])
    for a_, b_ in ((150, 300), (300, 450)):
        print(f"  standardized bearing-1 RMS, records {a_}-{b_ - 1}: mean {z1[a_:b_].mean():.2f}, SD {z1[a_:b_].std(ddof=1):.2f} (reference: 0 and 1)")
    print(f"  chapter 6 onset rule (6-record mean above mean + 6 SD of records 0-299): record {k_on}, {when(files[k_on])}")

    print("\nPart 2: two-sample Kolmogorov-Smirnov, windows of 36 records (6 hours) against records 0-149, bearing 1 RMS")
    ks = D.ks_windows(C["rms_b1"], C["rms_b1"][:150], 36, 150, 36)
    first = next(t for t, p in ks if p < 0.001)
    print("  windows starting at records 150-294 (healthy): p-values " + ", ".join(f"{p:.3f}" for t, p in ks if t < 300))
    print(f"  smallest p-value before record 500: {min(p for t, p in ks if t < 500):.4f} at record {min(((p, t) for t, p in ks if t < 500))[1]}")
    print(f"  first window with p < 0.001: records {first} to {first + 35} ({when(files[first + 35])} at its end)")
    print(f"  windows tested: {len(ks)}")
    ref = C["rms_b1"][:150]
    ds = [(t, D.ks_stat(ref, C["rms_b1"][t:t + 36])) for t, _ in ks]
    print("  statistic D of the healthy windows: " + ", ".join(f"{d:.3f}" for t, d in ds if t < 300)
          + f"; at record 402: {dict(ds)[402]:.3f}; at record 510: {dict(ds)[510]:.3f}")
    print("  same windows, asymptotic p-value with Stephens' correction (MATLAB kstest2): "
          + ", ".join(f"{D.ks_p_stephens(d, 150, 36):.3f}" for t, d in ds if t < 300))

    print("\nPart 3: split conformal intervals (alpha 0.2) for the forecasts of chapter 6, against its type-7 empirical intervals")
    S = F.make_series()
    meth = {m: F.SYN_METHODS[m] for m in ("snaive", "hw_h24", "ar24")}
    rows = F.rolling(S, meth, F.ORIGINS, F.H)
    res = {}
    for m in meth:
        res[m] = {"c": [], "e": [], "wc": [], "we": []}
    idx = {}
    for r in rows:
        idx.setdefault((r["series"], r["method"], r["h"]), []).append(r)
    for (s, m, h), rs in idx.items():
        rs.sort(key=lambda r: r["origin"])
        errs = []
        for k, r in enumerate(rs):
            yv = S[s][r["origin"] + h - 1]
            e = yv - r["point"]
            if k >= F.N_CAL:
                rad = D.conformal_radius(np.abs(errs), 0.2)
                lo, hi = r["point"] + F.q7(errs, 0.1), r["point"] + F.q7(errs, 0.9)
                res[m]["c"].append(abs(e) <= rad)
                res[m]["e"].append(lo <= yv <= hi)
                res[m]["wc"].append(2 * rad)
                res[m]["we"].append(hi - lo)
            errs.append(e)
    print(f"  {'method':<10}{'conformal':>10}{'type 7':>8}{'width ratio':>13}   (12 series x 10 origins x 24 steps = 2,880 values)")
    for m, v in res.items():
        print(f"  {m:<10}{np.mean(v['c']):10.3f}{np.mean(v['e']):8.3f}{np.mean(v['wc']) / np.mean(v['we']):13.3f}")
    print(f"  conformal ranks: n = 10 errors -> rank {math.ceil(11 * 0.8)}; n = 19 -> rank {math.ceil(20 * 0.8)}")
    y = C["rms_b1"]
    I = {"b1": y}
    rows = F.rolling(I, {"naive": F.IMS_METHODS["naive"]}, F.IMS_ORIGINS, F.IMS_H)
    cb, ca, wb, wa = [], [], [], []
    byh = {}
    for r in rows:
        byh.setdefault(r["h"], []).append(r)
    for h, rs in byh.items():
        rs.sort(key=lambda r: r["origin"])
        errs = []
        for k, r in enumerate(rs):
            e = y[r["origin"] + h - 1] - r["point"]
            if k >= F.IMS_NCAL:
                rad = D.conformal_radius(np.abs(errs), 0.2)
                (cb if r["origin"] < k_on else ca).append(abs(e) <= rad)
                (wb if r["origin"] < k_on else wa).append(2 * rad)
            errs.append(e)
    print(f"  bearing 1, naive forecast one hour ahead: coverage before the onset {np.mean(cb):.3f} ({len(cb)} values), "
          f"after {np.mean(ca):.3f} ({len(ca)} values); mean width {np.mean(wb):.4f} g before, {np.mean(wa):.4f} g after")

    a1 = alarms[("rms_b1", h_week)]
    last = len(files) - 1
    facts = {
        "machine": "IMS test rig, bearing 1 (Rexnord ZA-2115, 2,000 rpm, 6,000 lb radial load)",
        "test_start": when(files[0]),
        "last_record": when(files[last]),
        "indicator": "RMS of the bearing-1 accelerometer, one value every 10 minutes",
        "reference_rms_g": f"{C['rms_b1'][:150].mean():.4f}",
        "alarm_time": when(files[a1]),
        "alarm_rms_g": f"{C['rms_b1'][a1]:.4f}",
        "false_alarm_design": f"about one false alarm per {bb[h_week][0] / 144:.1f} days",
        "lead_time_hours": f"{(last - a1) / 6:.1f}",
        "max_rms_g": f"{C['rms_b1'].max():.4f}",
        "max_rms_time": when(files[int(np.argmax(C['rms_b1']))]),
        "other_bearings_alarm": ", ".join(f"bearing {b[-1]} at {when(files[alarms[(b, h_week)]])}" for b in ("rms_b2", "rms_b3", "rms_b4") if alarms[(b, h_week)]),
        "interval_coverage_before": f"{np.mean(cb):.2f}",
        "interval_coverage_after": f"{np.mean(ca):.2f}",
        "finding": "outer race failure of bearing 1 at the end of the test (data set readme)",
    }
    (F.HERE.parent / "expected").mkdir(exist_ok=True)
    json.dump(facts, open(D.HERE / "expected" / "facts7.json", "w"), indent=1)
    print("\nPart 4: facts for the report (expected/facts7.json)")
    for k, v in facts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
