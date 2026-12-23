"""WB3.6-b Fair comparison harness.

Scores any forecaster's prediction file under one protocol: the same series, origins, horizon and scale.
Part 1: protocol checks, shown on a well-formed file and on a damaged copy.
Part 2: synthetic series. The five classical baselines of WB3.6-a against Chronos-Bolt-Small (recorded run on
the author's PC, D56), scored on the 10 test origins; Chronos once with its own 0.1/0.9 quantiles and once
with the same empirical intervals as the baselines.
Part 3: the IMS bearing-1 RMS (P2), the same comparison, before and after the onset of WB3.6-a.
Part 4: cost: per-forecast time on the author's PC (recorded), model size.
Needs expected/baselines_*.csv (run wb3_6_a_baselines.py first). Run: python wb3_6_b_harness.py."""
import json

import numpy as np

import forecast6 as F

EXP, REC = F.HERE / "expected", F.HERE / "recorded"


def table(sc, title, methods=None):
    print(title)
    print(f"  {'method':<20}{'MASE':>8}{'rel. GM':>9}{'cover':>8}{'width':>8}")
    for m, v in sorted(sc.items(), key=lambda kv: kv[1]["mase"]):
        if methods and m not in methods:
            continue
        print(f"  {m:<20}{v['mase']:8.3f}{v.get('rel_gm', float('nan')):9.3f}{v['cov']:8.3f}{v['width']:8.3f}")


def with_emp(rows, series, origins, n_cal, h):
    """Chronos medians with the baselines' empirical intervals (method name chronos_emp)."""
    pts = [dict(series=r["series"], origin=r["origin"], h=r["h"], method="chronos_emp", point=r["point"]) for r in rows]
    return F.add_intervals(pts, series, n_cal)


def main():
    S = F.make_series()
    test = F.ORIGINS[F.N_CAL:]
    base = F.read_csv(EXP / "baselines_syn.csv")
    chron = F.read_csv(REC / "chronos_syn.csv")

    print("Part 1: protocol checks")
    print("  baselines file:", F.check_protocol(base, S, test, F.H) or "passes")
    ct = [r for r in chron if r["origin"] in test]
    print("  Chronos file (scored origins):", F.check_protocol(ct, S, test, F.H) or "passes")
    bad = [r for r in ct if not (r["series"] == "T2" and r["origin"] == test[3])]
    bad += [dict(ct[0], origin=test[-1] + F.STEP)]
    probs = F.check_protocol(bad, S, test, F.H)
    print(f"  damaged copy (one origin of T2 removed, one row past the last origin added): {len(probs)} problems, e.g.")
    for p in probs[:2] + probs[-1:]:
        print("   ", p)

    print("\nPart 2: synthetic series, 12 series x 10 scored origins x 24 steps")
    allrows = base + ct + [r for r in with_emp(chron, S, F.ORIGINS, F.N_CAL, F.H) if "lo" in r]
    sc = F.score(allrows, S, F.M)
    table(sc, "  all series")
    for fam in "STW":
        sub = {k: v for k, v in S.items() if k.startswith(fam)}
        table(F.score([r for r in allrows if r["series"].startswith(fam)], sub, F.M), f"  family {fam}",
              ["snaive", "naive", "hw", "hw_h24", "ar24", "gbm24", "chronos"])
    wins = sum(sc["chronos"]["per_series"][s] < min(sc[m]["per_series"][s] for m in F.SYN_METHODS) for s in S)
    print(f"  series where Chronos has the lowest MASE of all seven: {wins} of 12")
    print("  per-series MASE, Chronos vs best baseline:")
    for s in S:
        bm = min(F.SYN_METHODS, key=lambda m: sc[m]["per_series"][s])
        print(f"    {s}: chronos {sc['chronos']['per_series'][s]:.3f}  best baseline {bm} {sc[bm]['per_series'][s]:.3f}")

    print("\nPart 3: IMS bearing 1 RMS, horizon 6, 93 scored origins")
    y, files = F.ims_series()
    I = {"b1": y}
    itest = F.IMS_ORIGINS[F.IMS_NCAL:]
    ib = F.read_csv(EXP / "baselines_ims.csv")
    ic = F.read_csv(REC / "chronos_ims.csv")
    print("  Chronos file:", F.check_protocol([r for r in ic if r["origin"] in itest], I, itest, F.IMS_H) or "passes")
    rows = ib + [r for r in ic if r["origin"] in itest] + [r for r in with_emp(ic, I, F.IMS_ORIGINS, F.IMS_NCAL, F.IMS_H) if "lo" in r]
    k, _ = F.onset(y)
    table(F.score(rows, I, 1), "  all scored origins")
    table(F.score([r for r in rows if r["origin"] < k], I, 1), f"  before the onset (record {k})")
    table(F.score([r for r in rows if r["origin"] >= k], I, 1), f"  from the onset")
    o = itest[-1]
    last = [r for r in rows if r["origin"] == o and r["method"] in ("naive", "chronos")]
    print(f"  last origin {o} ({files[o]}, the first forecast record); last values seen:",
          " ".join(f"{y[o - 3 + i]:.3f}" for i in range(3)))
    print("  truth h1..h6:", " ".join(f"{y[o + i]:.3f}" for i in range(F.IMS_H)))
    for m in ("naive", "chronos"):
        rs = sorted([r for r in last if r["method"] == m], key=lambda r: r["h"])
        inside = sum(r["lo"] <= y[o + r["h"] - 1] <= r["hi"] for r in rs)
        print(f"    {m:<8} points", " ".join(f"{r['point']:.3f}" for r in rs))
        print(f"    {m:<8} 80%   ", " ".join(f"{r['lo']:.3f}-{r['hi']:.3f}" for r in rs), f"| inside: {inside} of 6")
    sc = [np.mean(np.abs(np.diff(y[:o_]))) for o_ in itest]
    print(f"  scale (mean |one-step change| of y[:origin]): first scored origin {sc[0]:.5f}, at the onset "
          f"{np.mean(np.abs(np.diff(y[:k]))):.5f}, last origin {sc[-1]:.5f}")

    print("\nPart 4: cost on the author's PC (Intel i7-7700HQ, 4 threads; recorded)")
    t = json.load(open(REC / "time6.json"))
    c = json.load(open(REC / "chronos_time6.json"))
    p = json.load(open(REC / "model_provenance.json"))
    for m in F.SYN_METHODS:
        print(f"  {m:<8} fit and forecast: {t[m]:.3f} ms")
    print(f"  chronos  forecast: {c['forecast_ms']:.1f} ms after a {c['load_s']:.1f} s model load; "
          f"weights {p['files']['model.safetensors']['bytes'] / 1e6:.1f} MB, {p['params']:,} parameters")


if __name__ == "__main__":
    main()
