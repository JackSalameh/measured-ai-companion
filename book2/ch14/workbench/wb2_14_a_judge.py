"""WB2.14-a  Judge audit, on replay: the local model as a judge of 90 answer pairs whose labels are known by
construction (make_eval14.py), each shown in both orders.

  correct  a right answer against the same sentence with a wrong value  (label: the right one)
  length   the right answer against the same answer padded with two filler sentences  (label: tie)
  self     the author's right answer against the model's own right answer from chapter 10  (label: tie)

For every pair and order the judge's choice is the letter with the larger probability among the first token's top 10.
Reported: choices by position; agreement with the labels in each order and in both; position consistency (the same
underlying answer chosen in both orders); agreement between the two orders as two raters (Cohen's kappa); and the
position-averaged preference P(x) = (P(x | x shown first) + P(x | x shown second)) / 2 with a sign test.
Run: python wb2_14_a_judge.py
"""
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "ch05" / "workbench"))
import eval5  # noqa: E402

REC = HERE / "expected" / "recorded" / "run14_judge.jsonl"


def sign_test(k, n):
    """Two-sided exact binomial test of k successes in n at p = 0.5."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def kappa(a, b):
    """Cohen's kappa for two raters' binary choices (lists of 0/1)."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def load():
    data = json.loads((HERE / "eval14.json").read_text(encoding="utf-8"))
    pairs = {p["id"]: p for p in data["pairs"]}
    by = {}
    for line in REC.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by.setdefault(r["pair"], {})[r["order"]] = r
    return pairs, by


def main():
    pairs, by = load()
    print(f"WB2.14-a  Judge audit: {len(by)} pairs, each in both orders ({2 * len(by)} judgements)")
    for kind in ("correct", "length", "self"):
        ids = [i for i in by if pairs[i]["kind"] == kind]
        n = len(ids)
        first = {o: sum(by[i][o]["p_a"] >= by[i][o]["p_b"] for i in ids) for o in ("xy", "yx")}
        # x chosen? in order xy x is A; in order yx x is B
        x_xy = [int(by[i]["xy"]["p_a"] >= by[i]["xy"]["p_b"]) for i in ids]
        x_yx = [int(by[i]["yx"]["p_b"] > by[i]["yx"]["p_a"]) for i in ids]
        consistent = sum(a == b for a, b in zip(x_xy, x_yx))
        pref = [(by[i]["xy"]["p_a"] / (by[i]["xy"]["p_a"] + by[i]["xy"]["p_b"])
                 + by[i]["yx"]["p_b"] / (by[i]["yx"]["p_a"] + by[i]["yx"]["p_b"])) / 2 for i in ids]
        lean_x = sum(p > 0.5 for p in pref)
        lean_y = sum(p < 0.5 for p in pref)
        print(f"{kind} ({n} pairs): first answer chosen in order xy {first['xy']}/{n}, in order yx {first['yx']}/{n};"
              f" same underlying answer in both orders {consistent}/{n}; agreement between orders {consistent}/{n},"
              f" Cohen's kappa {kappa(x_xy, x_yx):.2f}")
        if kind == "correct":
            r_xy, r_yx = sum(x_xy), sum(x_yx)
            both = sum(a and b for a, b in zip(x_xy, x_yx))
            for lab, k in (("right answer shown first", r_xy), ("right answer shown second", r_yx), ("right in both orders", both)):
                lo, hi = eval5.clopper_pearson(k, n)
                print(f"   agreement with the labels, {lab}: {k}/{n} [{lo:.2f}, {hi:.2f}]")
            k2 = r_xy + r_yx
            print(f"   agreement with the labels over all {2 * n} judgements: {k2}/{2 * n} = {k2 / (2 * n):.3f}")
        print(f"   position-averaged P(x): mean {sum(pref) / n:.4f}, range {min(pref):.4f} to {max(pref):.4f};"
              f" pairs leaning to x {lean_x}, to y {lean_y}; sign test p = {sign_test(lean_x, lean_x + lean_y):.2g}")
    pa = [r["p_a"] / (r["p_a"] + r["p_b"]) for o in by.values() for r in o.values()]
    print(f"all judgements: letter A chosen {sum(p >= 0.5 for p in pa)}/{len(pa)}; mean P(A) {sum(pa) / len(pa):.4f}")


if __name__ == "__main__":
    main()
