"""WB3.12-a  Evaluation statistics (chapter 12, Volume III).

Part 1  Clustered error bars. (a) The P1 rules (Volume I's rules v2) on all 618 tickets, clustered by the 32
        templates; (b) the 480 sampled answers of chapter 5, clustered by the 60 problems. Naive, clustered
        (Miller 2024, eq. 4) and cluster-bootstrap standard errors.
Part 2  Power. The variance of paired differences from chapter 5 (greedy against a vote of 8), the minimum
        detectable effect at 60 problems and the number of problems for a 5-point difference; a simulation
        checks that the formula's n gives the stated power.
Part 3  Five systems, ten pairwise comparisons on the same 60 problems: paired sign-flip p-values, then no
        correction, Holm and Benjamini-Hochberg.
Part 4  The same procedures on simulated evaluations where the truth is known: five equal systems (family-wise
        error), and five systems of which two are better (false discoveries and power).
"""
import itertools
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2 = SP.volume(2) / "ch01" / "workbench"
sys.path.insert(0, str(B2))
sys.path.insert(0, str(HERE))
import p1_pipeline as p1  # noqa: E402
import ch5systems12 as c5  # noqa: E402
import evalstats12 as es  # noqa: E402

SEED = 2121
BOOT = 20000
FLIPS = 200000
SIMS = 4000


def part1(rng):
    texts, y, groups = p1.load()
    pred = [p1.Rules().predict(t) for t in texts]
    s = np.array([float(a == b) for a, b in zip(pred, y)])
    rows = [("P1 rules, tickets by template", s, groups)]
    _, _, _, sr = c5.systems()
    rows.append(("chapter 5 samples, by problem", np.array([x for _, x in sr]), np.array([p for p, _ in sr])))
    out = []
    for name, sc, cl in rows:
        nse, cse = es.naive_se(sc), es.clustered_se(sc, cl)
        bse = es.cluster_bootstrap_se(sc, cl, BOOT, rng)
        k = len(np.unique(cl))
        out.append({"name": name, "n": len(sc), "k": k, "mean": float(sc.mean()), "naive": nse, "clustered": cse,
                    "boot": bse, "ratio": cse / nse, "neff": len(sc) * (nse / cse) ** 2})
    return out


def part2(rng):
    _, templ, sysd, _ = c5.systems()
    a, b = np.array(sysd["vote of 8"]), np.array(sysd["greedy"])
    d = a - b
    omega2 = float(np.var(d))
    n0 = len(d)
    res = {"diff": float(d.mean()), "omega2": omega2, "corr": float(np.corrcoef(a, b)[0, 1]),
           "se_paired": es.paired_se(a, b), "se_unpaired": es.unpaired_se(a, b),
           "mde60": es.mde(omega2, n0), "se_paired_tmpl": es.clustered_paired_se(a, b, templ),
           "tmpl_means": {t: (float(a[np.array(templ) == t].mean()), float(b[np.array(templ) == t].mean()))
                          for t in sorted(set(templ))}, "n5": es.sample_size(omega2, 0.05), "n3": es.sample_size(omega2, 0.03)}
    # simulation: on each question the two systems disagree with probability 2r + delta: B alone right with
    # probability r + delta, A alone right with probability r. The paired difference is +1, -1 or 0, its
    # variance omega^2 = 2r + delta - delta^2, and it stays close to 2r under no difference.
    sim = []
    r = 0.10
    for delta in (0.05, 0.10):
        om = 2 * r + delta - delta ** 2
        n = math.ceil(es.sample_size(om, delta))
        hits = 0
        for _ in range(SIMS):
            u = rng.random(n)
            dd = np.where(u < r + delta, 1.0, np.where(u < 2 * r + delta, -1.0, 0.0))
            se = dd.std() / math.sqrt(n)
            hits += se > 0 and abs(dd.mean()) / se >= es.z(0.025)
        sim.append({"delta": delta, "omega2": om, "n": n, "power": hits / SIMS})
    res["sim"] = sim
    return res


def part3(rng):
    _, templ, sysd, _ = c5.systems()
    names = list(sysd)
    pairs = list(itertools.combinations(range(len(names)), 2))
    rows = []
    for i, j in pairs:
        a, b = np.array(sysd[names[i]]), np.array(sysd[names[j]])
        rows.append({"a": names[i], "b": names[j], "diff": float(a.mean() - b.mean()),
                     "se": es.paired_se(a, b), "se_t": es.clustered_paired_se(a, b, templ),
                     "p": es.signflip_p(a, b, FLIPS, rng)})
    p = np.array([r["p"] for r in rows])
    raw, h, b, yb = p <= 0.05, es.holm(p), es.bh(p), es.by(p)
    for r, x, y_, w, v in zip(rows, raw, h, b, yb):
        r.update(raw=bool(x), holm=bool(y_), bh=bool(w), by=bool(v))
    means = {k: (float(np.mean(v)), es.naive_se(v)) for k, v in sysd.items()}
    return {"rows": rows, "means": means}


def simulate(effects, n, rng, sims):
    """Five systems on n questions. Each question has a difficulty u ~ U(0,1) shared by all systems; a system is
    right when u + noise < its accuracy, with independent noise N(0, 0.15) per system and question, which makes
    scores correlated across systems. Pairwise paired z tests (normal approximation) at 0.05."""
    k = len(effects)
    pairs = list(itertools.combinations(range(k), 2))
    true_diff = np.array([effects[i] != effects[j] for i, j in pairs])
    out = {"raw": [0, 0, 0, 0], "holm": [0, 0, 0, 0], "bh": [0, 0, 0, 0], "by": [0, 0, 0, 0]}   # any false, false, true, rejections
    for _ in range(sims):
        u = rng.random(n)
        sc = (u[None, :] + rng.normal(0, 0.15, (k, n)) < np.array(effects)[:, None]).astype(float)
        ps = []
        for i, j in pairs:
            d = sc[i] - sc[j]
            se = d.std() / math.sqrt(n)
            zz = abs(d.mean()) / se if se > 0 else 0.0
            ps.append(2 * es.norm.sf(zz))
        ps = np.array(ps)
        for name, rej in (("raw", ps <= 0.05), ("holm", es.holm(ps)), ("bh", es.bh(ps)), ("by", es.by(ps))):
            f = int(np.sum(rej & ~true_diff))
            t = int(np.sum(rej & true_diff))
            out[name][0] += f > 0
            out[name][1] += f / max(1, f + t)
            out[name][2] += t
            out[name][3] += f + t
    ntrue = int(true_diff.sum())
    return {m: {"fwer": v[0] / sims, "fdr": v[1] / sims,
                "power": (v[2] / (sims * ntrue)) if ntrue else float("nan")} for m, v in out.items()}, ntrue


def part4(rng):
    null, _ = simulate([0.70] * 5, 200, rng, SIMS)
    mixed, ntrue = simulate([0.70, 0.70, 0.70, 0.78, 0.78], 200, rng, SIMS)
    return {"null": null, "mixed": mixed, "ntrue": ntrue}


def main():
    rng = np.random.default_rng(SEED)
    r1 = part1(rng)
    print(f"Part 1  Clustered standard errors (cluster bootstrap: {BOOT:,} resamples of clusters)")
    print("  data                              questions  clusters   mean    naive SE  clustered SE  bootstrap SE"
          "  ratio  effective n")
    for r in r1:
        print(f"  {r['name']:32s}  {r['n']:9d}  {r['k']:8d}  {r['mean']:.4f}  {r['naive']:.4f}    {r['clustered']:.4f}"
              f"        {r['boot']:.4f}      {r['ratio']:.2f}  {r['neff']:.1f}")
    r2 = part2(rng)
    print("\nPart 2  Power (chapter 5: vote of 8 minus greedy, 60 problems, paired)")
    print(f"  mean difference {r2['diff']:.4f}; correlation of scores {r2['corr']:.4f}; omega^2 = variance of the "
          f"differences {r2['omega2']:.4f}")
    print(f"  paired SE {r2['se_paired']:.4f}; unpaired SE {r2['se_unpaired']:.4f}; paired SE clustered on the 4 templates "
          f"{r2['se_paired_tmpl']:.4f} (4 clusters: indicative only)")
    print("  accuracy by template, vote of 8 / greedy: " + "; ".join(
        f"{t}: {x:.3f} / {y:.3f}" for t, (x, y) in r2["tmpl_means"].items()))
    print(f"  minimum detectable effect at n = 60 (alpha 0.05, power 0.80): {r2['mde60']:.4f}")
    print(f"  problems needed for a 5-point difference: {r2['n5']:.1f}; for a 3-point difference: {r2['n3']:.1f}")
    print(f"  simulation ({SIMS:,} evaluations each): the systems disagree on 2r + delta of the questions, r = 0.10")
    for s in r2["sim"]:
        print(f"    delta {s['delta']:.2f}: omega^2 {s['omega2']:.4f}, formula n {s['n']}, simulated power {s['power']:.4f}")
    r3 = part3(rng)
    print(f"\nPart 3  Five systems on the same 60 problems (paired sign-flip test, {FLIPS:,} flips)")
    for k, (m, se) in r3["means"].items():
        print(f"  {k:18s} {m:.4f} (SE {se:.4f})")
    print("  comparison                              difference  paired SE  p-value   raw  Holm  BH    BY    "
          "SE clustered on templates")
    for r in r3["rows"]:
        print(f"  {r['a'] + ' vs ' + r['b']:38s}  {r['diff']:+.4f}     {r['se']:.4f}     {r['p']:.6f}  "
              f"{'yes' if r['raw'] else 'no':4s}  {'yes' if r['holm'] else 'no':4s}  {'yes' if r['bh'] else 'no':4s}  "
              f"{'yes' if r['by'] else 'no':4s}  {r['se_t']:.4f}")
    print(f"  rejections: raw {sum(r['raw'] for r in r3['rows'])}, Holm {sum(r['holm'] for r in r3['rows'])}, "
          f"BH {sum(r['bh'] for r in r3['rows'])}, BY {sum(r['by'] for r in r3['rows'])} of {len(r3['rows'])}")
    print(f"  smallest p-value the test can give: 1/{FLIPS + 1:,} = {1 / (FLIPS + 1):.6f}")
    r4 = part4(rng)
    print(f"\nPart 4  Simulated evaluations, 200 questions, ten pairwise tests at 0.05, {SIMS:,} runs")
    print("  five equal systems (accuracy 0.70):")
    for m in ("raw", "holm", "bh", "by"):
        print(f"    {m:5s} chance of at least one false difference {r4['null'][m]['fwer']:.4f}")
    print(f"  two systems better (0.70, 0.70, 0.70, 0.78, 0.78; {r4['ntrue']} true differences):")
    for m in ("raw", "holm", "bh", "by"):
        print(f"    {m:5s} at least one false {r4['mixed'][m]['fwer']:.4f}; false discovery rate "
              f"{r4['mixed'][m]['fdr']:.4f}; power {r4['mixed'][m]['power']:.4f}")
    return r1, r2, r3, r4


if __name__ == "__main__":
    main()
