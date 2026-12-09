"""WB2.6-b Digit analysis and anomaly baseline (chapter 6, Volume II).

Part 1. First-digit test against Benford's law (chi-square, 8 degrees of freedom) on: the 5,040 payments of
        gen6.py; the first 500 of them; and the debit amounts of the frozen series ledger (P3).
Part 2. Two detectors on the payments, scored against the 40 planted anomalies (PR-04): the robust z-score of
        log10(amount) (Iglewicz and Hoaglin; flag at |M| > 3.5) and an isolation forest on (log10 amount, posting
        hour) (100 trees, subsample 256, series generator seed 6603, and four more seeds for the spread). Precision and recall at review budgets of 50
        and 200 items, and how many of each planted kind each finds within 200; then counts per EUR 100 band
        around an approval limit of 10,000, a domain rule.
Part 3. Alert budget from the base rate: what a budget of 50 items can find at best.
Part 4. Evidence log: one JSON record per item in the isolation forest's top 50, written to out/evidence_log.jsonl;
        the first two records are printed (the code and data hashes are in the file).
Part 5. Power of the chi-square test: fresh lognormal amounts from the same distribution, n = 5,000 to 1,000,000.
"""
import csv
import hashlib
import json
import pathlib

import numpy as np

import anomaly6 as an
import gen6

HERE = pathlib.Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load():
    gen6.write()
    rows = list(csv.DictReader((gen6.OUT / "payments.csv").open(encoding="utf-8")))
    ids = np.array([r["payment_id"] for r in rows])
    x = np.array([float(r["amount"]) for r in rows])
    h = np.array([int(r["hour"]) for r in rows])
    lab = np.array([r["planted"] for r in rows])
    return ids, x, h, lab


def part1(x):
    print("Part 1. First digits against Benford's law")
    led = [float(r["debit"]) for r in csv.DictReader(gen6.LEDGER.open(encoding="utf-8")) if float(r["debit"]) > 0]
    print("  digit                       " + " ".join(f"{d:6d}" for d in range(1, 10)))
    print("  Benford share               " + " ".join(f"{p:6.3f}" for p in an.BENFORD))
    for name, data in (("payments (5,040)", x), ("first 500 payments", x[:500]), ("series ledger debits (361)", led)):
        obs, exp, chi2, p, mad = an.first_digit_test(data)
        print(f"  {name:27s} " + " ".join(f"{o / obs.sum():6.3f}" for o in obs))
        print(f"  {'':27s} chi-square {chi2:8.2f}, p = {p:.3g}, mean absolute deviation {mad:.4f}")


def ranks(score):
    r = np.empty(len(score), int)
    r[np.argsort(-score, kind="mergesort")] = np.arange(1, len(score) + 1)
    return r


def part2(x, h, lab):
    print("\nPart 2. Two detectors against the 40 planted anomalies")
    z = an.robust_z(np.log10(x))
    X = np.c_[np.log10(x), h]
    s = an.IsolationForest(100, 256, 6603).fit(X).score(X)
    planted = lab != ""
    out = {}
    for name, score, flag in (("robust z of log10 amount", np.abs(z), np.abs(z) > 3.5), ("isolation forest", s, None)):
        r = ranks(score)
        line = f"  {name}"
        if flag is not None:
            line += f": flagged at |M| > 3.5: {flag.sum()} ({np.sum(flag & planted)} planted)"
        print(line)
        for b in (50, 200):
            top = r <= b
            print(f"    budget {b:3d}: precision {np.sum(top & planted) / b:.3f}, recall {np.sum(top & planted) / planted.sum():.3f}")
        print("    found within 200, by kind: " + ", ".join(f"{k} {np.sum((r <= 200) & (lab == k))} of {np.sum(lab == k)}" for k in ("large", "night", "limit")))
        out[name] = (score, r)
    print("  isolation forest with five generator seeds (6603 to 6607): planted in top 50 / in top 200 / night in top 200")
    rec200 = []
    for sd in range(6603, 6608):
        r = ranks(an.IsolationForest(100, 256, sd).fit(X).score(X))
        rec200.append(np.sum((r <= 200) & planted) / planted.sum())
        print(f"    seed {sd}: {np.sum((r <= 50) & planted):3d} {np.sum((r <= 200) & planted):4d} {np.sum((r <= 200) & (lab == 'night')):4d}")
    print(f"    mean recall at 200 over the five seeds {np.mean(rec200):.3f} (range {min(rec200):.3f} to {max(rec200):.3f})")
    rz_rank = out["robust z of log10 amount"][1]
    lim = np.sort(rz_rank[lab == "limit"])
    print(f"  robust z ranks of the 10 limit payments: {lim.min()} to {lim.max()}; recall at budget 210: "
          f"{np.sum((rz_rank <= 210) & planted) / planted.sum():.3f}")
    ri, rz = out["isolation forest"][1], out["robust z of log10 amount"][1]
    print(f"  both in their top 50: {np.sum((ri <= 50) & (rz <= 50))} items")
    print("  a domain rule instead: payments per band of EUR 100 around the approval limit of 10,000")
    for lo in range(9500, 10400, 100):
        n = int(np.sum((x >= lo) & (x < lo + 100)))
        print(f"    {lo:6,d} to {lo + 100:6,d}: {n:3d}" + ("   <- just under the limit" if lo == 9900 else ""))
    return out


def part3(lab):
    n, k = len(lab), int(np.sum(lab != ""))
    print(f"\nPart 3. Base rate {k} of {n} = {k / n:.4f}. A budget of 50 reviews holds at most {min(50, k)} planted items "
          f"(recall at most {min(50, k) / k:.3f}); a random choice of 50 is expected to hold {50 * k / n:.2f}")


def part4(ids, x, h, out):
    s, r = out["isolation forest"]
    log = gen6.OUT / "evidence_log.jsonl"
    data_hash = sha(gen6.OUT / "payments.csv")
    code_hash = {f: sha(path) for f, path in (("anomaly6.py", HERE / "anomaly6.py"), ("rng.py", an.RNG_PATH),
                                                  ("wb2_6_b_digits_anomalies.py", HERE / "wb2_6_b_digits_anomalies.py"))}
    recs = []
    for i in np.argsort(r)[:50]:
        recs.append(dict(item=str(ids[i]), source="payments.csv", source_sha256=data_hash, file_line=int(i) + 2,
                         values=dict(amount=float(x[i]), hour=int(h[i])), rule="isolation forest on (log10 amount, hour)",
                         parameters=dict(trees=100, subsample=256, seed=6603), score=round(float(s[i]), 4), rank=int(r[i]),
                         code=sorted(code_hash), code_sha256=code_hash, status="lead, to be reviewed"))
    with log.open("w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"\nPart 4. Evidence log (file_line counts the header as line 1): {len(recs)} records in out/evidence_log.jsonl; first two (hashes omitted here):")
    for rec in recs[:2]:
        show = {k: v for k, v in rec.items() if not k.endswith("sha256")}
        print("  " + json.dumps(show))


def part5():
    print("\nPart 5. The chi-square test as the sample grows: fresh lognormal draws (median 800, log-sd 1.2, seed 6604)")
    g = an.Rng(6604)
    x = np.exp(np.log(800) + 1.2 * np.array([g.normal() for _ in range(1_000_000)]))
    for n in (5_000, 50_000, 1_000_000):
        obs, exp, chi2, p, mad = an.first_digit_test(x[:n])
        print(f"  n = {n:9,d}: chi-square {chi2:9.2f}, p = {p:.3g}, mean absolute deviation {mad:.4f}")


if __name__ == "__main__":
    print("WB2.6-b. Digit analysis and anomaly baseline")
    ids, x, h, lab = load()
    part1(x)
    out = part2(x, h, lab)
    part3(lab)
    part4(ids, x, h, out)
    part5()
