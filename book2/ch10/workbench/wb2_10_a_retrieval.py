"""WB2.10-a  Retrieval lab: BM25, LSA vectors, a model's embeddings (replayed), fusion and reranking, scored against
the planted facts of make_docs10.py by recall at k and mean reciprocal rank (cut-off 10).

Run: python wb2_10_a_retrieval.py   (seconds; the model's embeddings and reranking scores are read from
expected/recorded/, recorded on the author's PC, so no model or key is needed)
"""
import json
import pathlib

import numpy as np

import rag10 as r

HERE = pathlib.Path(__file__).parent
REC = HERE / "expected" / "recorded"
SIZE, OVERLAP, LSA_RANK = 60, 20, 40
KS = (1, 3, 5, 10)


def score_table(name, ranks, ch, qs):
    rec = {k: sum(r.recall_at(x, ch, q, k) for x, q in zip(ranks, qs)) for k in KS}
    mrr = float(np.mean([r.reciprocal_rank(x, ch, q) for x, q in zip(ranks, qs)]))
    by = {t: (sum(r.recall_at(x, ch, q, 3) for x, q in zip(ranks, qs) if q["type"] == t), sum(q["type"] == t for q in qs))
          for t in ("lexical", "paraphrase", "identifier")}
    n = len(qs)
    print(f"   {name:<34} " + "  ".join(f"R@{k} {rec[k]:>2}/{n}" for k in KS) + f"  MRR {mrr:.3f}   R@3 by type: "
          + ", ".join(f"{t} {a}/{b}" for t, (a, b) in by.items()))
    return rec, mrr


def main():
    docs, qs = r.load()
    print("WB2.10-a  Retrieval lab")
    n_words = sum(len(s.split()) for d in docs for s in d["sections"])
    print(f"   corpus: {len(docs)} documents, {n_words} words; {len(qs)} questions with planted answers")

    # 1. cosine by hand on a three-word vocabulary
    q, a, b = np.array([1, 1, 0]), np.array([2, 1, 0]), np.array([0, 1, 3])
    print(f"1. cosine example: q=(1,1,0), a=(2,1,0), b=(0,1,3): cos(q,a) = {r.cosine(q, a):.4f}, cos(q,b) = {r.cosine(q, b):.4f}")

    # 2. chunk size and overlap (BM25 and LSA)
    print("2. chunk size and overlap (words), recall at 3 and MRR")
    for size, ov in ((30, 0), (30, 10), (60, 0), (60, 20), (120, 0), (120, 30)):
        ch = r.chunk(docs, size, ov)
        texts = [c["text"] for c in ch]
        ans = sum(any(r.relevant(c, q) for c in ch) for q in qs)
        out = []
        for name, model in (("BM25", r.BM25(texts)), ("LSA", r.LSA(texts, LSA_RANK))):
            ranks = [r.ranking(model.score(q["question"])) for q in qs]
            rec3 = sum(r.recall_at(x, ch, q, 3) for x, q in zip(ranks, qs))
            mrr = float(np.mean([r.reciprocal_rank(x, ch, q) for x, q in zip(ranks, qs)]))
            out.append(f"{name} R@3 {rec3}/{len(qs)} MRR {mrr:.3f}")
        print(f"   size {size:>3}, overlap {ov:>2}: {len(ch):>3} chunks, answer inside one chunk for {ans}/{len(qs)};  " + ";  ".join(out))

    # 3. the main comparison at size 60, overlap 20
    ch = r.chunk(docs, SIZE, OVERLAP)
    texts = [c["text"] for c in ch]
    bm, ls = r.BM25(texts), r.LSA(texts, LSA_RANK)
    E = [json.loads(x) for x in (REC / "run10_embed.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert [e["id"] for e in E if e["kind"] == "chunk"] == [c["id"] for c in ch], "embedding file does not match the chunks"
    C = np.array([e["vector"] for e in E if e["kind"] == "chunk"])
    Qv = {e["id"]: np.array(e["vector"]) for e in E if e["kind"] == "question"}
    print(f"3. size {SIZE}, overlap {OVERLAP}: {len(ch)} chunks; LSA rank {LSA_RANK}; model embeddings: {E[0]['model_path']},"
          f" mean pooling, {C.shape[1]} dimensions, recorded {E[0]['when'][:10]}")
    R = {"BM25": [r.ranking(bm.score(q["question"])) for q in qs],
         "LSA": [r.ranking(ls.score(q["question"])) for q in qs],
         "model embeddings": [r.ranking(r.cosine_rows(C, Qv[q["qid"]])) for q in qs]}
    R["BM25 + LSA (RRF)"] = [r.rrf([a, b]) for a, b in zip(R["BM25"], R["LSA"])]
    R["BM25 + model (RRF)"] = [r.rrf([a, b]) for a, b in zip(R["BM25"], R["model embeddings"])]
    rr = [json.loads(x) for x in (REC / "run10_rerank.jsonl").read_text(encoding="utf-8").splitlines() if x]
    ix = {c["id"]: i for i, c in enumerate(ch)}
    rer = []
    for q, base in zip(qs, R["BM25 + LSA (RRF)"]):
        top = sorted((x for x in rr if x["qid"] == q["qid"]), key=lambda x: (-x["p_yes"], base.index(ix[x["chunk"]])))
        assert [ix[x["chunk"]] for x in sorted(top, key=lambda x: base.index(ix[x["chunk"]]))] == base[:10]
        rer.append([ix[x["chunk"]] for x in top] + base[10:])
    R["BM25 + LSA, model reranks top 10"] = rer
    res = {k: score_table(k, v, ch, qs) for k, v in R.items()}

    from scipy import stats
    def cp(x, n):
        lo = stats.beta.ppf(0.025, x, n - x + 1) if x else 0.0
        hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
        return lo, hi
    print("   95% exact (Clopper-Pearson) intervals for recall at 3: " + "; ".join(
        f"{k} {res[k][0][3]}/36: {cp(res[k][0][3], 36)[0]:.2f} to {cp(res[k][0][3], 36)[1]:.2f}" for k in ("BM25", "LSA", "model embeddings")))

    # 4. paired comparison of the reranker with the order it reranks (recall at 3)
    base, new = R["BM25 + LSA (RRF)"], R["BM25 + LSA, model reranks top 10"]
    lost = sum(r.recall_at(x, ch, q, 3) and not r.recall_at(y, ch, q, 3) for x, y, q in zip(base, new, qs))
    won = sum(r.recall_at(y, ch, q, 3) and not r.recall_at(x, ch, q, 3) for x, y, q in zip(base, new, qs))
    from math import comb
    n = lost + won
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, won) + 1)) / 2 ** n) if n else 1.0
    print(f"4. reranking vs the order it reranks, recall at 3 per question: lost {lost}, gained {won}; exact McNemar p = {p:.3g}")
    py = [x["p_yes"] for x in rr]
    relv = [x["p_yes"] for x in rr if r.relevant(ch[ix[x["chunk"]]], next(q for q in qs if q["qid"] == x["qid"]))]
    print(f"   model's P(yes): mean {np.mean(py):.3f} over {len(py)} pairs; mean {np.mean(relv):.3f} over the {len(relv)} pairs whose"
          f" chunk holds the answer; mean {(sum(py) - sum(relv)) / (len(py) - len(relv)):.3f} over the others")

    # 5. the retrieval budget: recall at k against the words the context holds, and the cost of reranking
    print("5. retrieval budget (BM25 + LSA): k, recall at k, mean words of context per question")
    for k in KS:
        w = np.mean([sum(len(ch[i]["text"].split()) for i in x[:k]) for x in R["BM25 + LSA (RRF)"]])
        print(f"   k = {k:>2}: recall {res['BM25 + LSA (RRF)'][0][k]:>2}/{len(qs)}, {w:.0f} words")
    lat = [x["latency_s"] for x in rr]
    per_q = np.mean([sum(x["latency_s"] for x in rr if x["qid"] == q["qid"]) for q in qs])
    print(f"   reranking: {len(lat)} model calls, mean {np.mean(lat):.3f} s per call, mean {per_q:.2f} s per question"
          f" on the author's PC (4 CPU threads)")

    # 6. LSA rank: few dimensions merge words that occur together; many approach plain TF-IDF
    out = []
    for rank in (5, 10, 20, 40):
        m = r.LSA(texts, rank)
        rk = [r.ranking(m.score(q["question"])) for q in qs]
        para = sum(r.recall_at(x, ch, q, 3) for x, q in zip(rk, qs) if q["type"] == "paraphrase")
        out.append(f"rank {rank}: R@3 {sum(r.recall_at(x, ch, q, 3) for x, q in zip(rk, qs))}/{len(qs)} (paraphrase {para}/15)")
    print("6. LSA rank: " + "; ".join(out))


if __name__ == "__main__":
    main()
