"""ex10_examples: the small worked examples of chapter 10, step by step (BM25, reciprocal rank fusion, the metrics)."""
import math

import rag10 as r

DOCS = ["refund within 30 days of delivery",
        "refund sent to the card within 10 days",
        "delivery is free above 39 euros and takes 3 days"]
QUERY = "refund days"


def main():
    print("ex10_examples")
    bm = r.BM25(DOCS)
    print(f"BM25 example: N = {bm.N} documents, average length {bm.avdl:.4f} terms (stop words removed), k1 = 1.2, b = 0.75")
    for t in r.terms(QUERY):
        n = sum(t in d for d in bm.docs)
        rsj = math.log((bm.N - n + 0.5) / (n + 0.5))
        print(f"   term {t!r}: in {n} documents, IDF = ln(1 + ({bm.N} - {n} + 0.5)/({n} + 0.5)) = {bm.idf[t]:.4f}"
              f" (without the 1 +, as in eq. 3.3: {rsj:.4f})")
    for j, d in enumerate(bm.docs, 1):
        B = (1 - 0.75) + 0.75 * len(d) / bm.avdl
        parts = []
        for t in r.terms(QUERY):
            tf = d.count(t)
            parts.append(f"{t}: tf {tf} -> {tf / (1.2 * B + tf) * bm.idf[t]:.4f}" if tf else f"{t}: tf 0 -> 0")
        print(f"   doc {j} ({len(d)} terms, B = {B:.4f}): " + "; ".join(parts) + f"; score {bm.score(QUERY)[j - 1]:.4f}")
    a, b = [2, 0, 1], [0, 1, 2]           # two rankings of documents 0, 1, 2 (best first)
    fused = r.rrf([a, b])
    s = {i: sum(1 / (60 + x.index(i) + 1) for x in (a, b)) for i in range(3)}
    print("RRF example: ranking A = (doc 3, doc 1, doc 2), ranking B = (doc 1, doc 2, doc 3), k = 60: "
          + ", ".join(f"doc {i + 1} {s[i]:.5f}" for i in range(3)) + f"; fused order " + ", ".join(f"doc {i + 1}" for i in fused))
    ranks = [1, 3, None, 2]
    rr = [1 / p if p else 0 for p in ranks]
    print(f"metrics example: first relevant chunk at ranks {ranks}: recall at 1 = {sum(p == 1 for p in ranks)}/4,"
          f" recall at 3 = {sum(bool(p) and p <= 3 for p in ranks)}/4, MRR = ({' + '.join(f'{x:.4f}' for x in rr)})/4 = {sum(rr) / 4:.4f}")


if __name__ == "__main__":
    main()
