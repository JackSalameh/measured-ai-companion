"""rag10: the retrieval building blocks of chapter 10 (Volume II), standard library and NumPy only.

chunk()    fixed-size word windows with overlap, inside each document (a chunk never spans two documents)
BM25       Robertson and Zaragoza (2009), eq. 3.15; IDF as in Lucene (never negative) or eq. 3.3; k1 1.2, b 0.75
LSA        Deerwester et al. (1990): TF-IDF matrix of the chunks, truncated SVD, queries folded in
cosine()   cosine similarity; rrf() reciprocal rank fusion (Cormack et al. 2009, k = 60)
recall_at(), reciprocal_rank()  evaluation against the planted facts
"""
import json
import math
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).parent
STOP = set("a an and are as at be by can do does for from how i if in is it its me my of on or our so that the "
           "their them then there this to was we what when where which who will with you your".split())


def words(text):
    return re.findall(r"[a-z0-9]+(?:[.:-][a-z0-9]+)*", text.lower())


def terms(text):
    return [w for w in words(text) if w not in STOP]


def load():
    docs = json.loads((HERE / "docs10.json").read_text(encoding="utf-8"))
    qs = json.loads((HERE / "questions10.json").read_text(encoding="utf-8"))
    return docs, qs


def chunk(docs, size=60, overlap=20, traps=True):
    """Split each document into windows of `size` words that start every size - overlap words."""
    out = []
    step = size - overlap
    for d in docs:
        if not traps and d["doc"].startswith("X"):
            continue
        w = " ".join(d["sections"]).split()
        starts = list(range(0, max(1, len(w) - overlap), step)) or [0]
        for j, s in enumerate(starts):
            out.append({"id": f"{d['doc']}-{j}", "doc": d["doc"], "title": d["title"], "text": " ".join(w[s:s + size])})
    return out


def relevant(ch, q):
    """A chunk is relevant to a question when it comes from the question's article and contains the planted fact."""
    return ch["doc"] == q["doc"] and q["fact"] in ch["text"]


class BM25:
    """idf="lucene": ln(1 + (N - n + 0.5)/(n + 0.5)), never negative (Lucene's BM25Similarity); idf="rsj": eq. 3.3 of
    Robertson and Zaragoza, ln((N - n + 0.5)/(n + 0.5)), negative for a term in more than half the documents."""

    def __init__(self, texts, k1=1.2, b=0.75, idf="lucene"):
        self.k1, self.b = k1, b
        self.docs = [terms(t) for t in texts]
        self.N = len(self.docs)
        self.avdl = sum(len(d) for d in self.docs) / self.N
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        plus = 1.0 if idf == "lucene" else 0.0
        self.idf = {t: math.log(plus + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query):
        q = terms(query)
        out = []
        for d in self.docs:
            B = (1 - self.b) + self.b * len(d) / self.avdl
            s = 0.0
            for t in set(q):
                tf = d.count(t)
                if tf:
                    s += tf / (self.k1 * B + tf) * self.idf[t]
            out.append(s)
        return np.array(out)


class LSA:
    def __init__(self, texts, rank=40):
        self.vocab = sorted({t for x in texts for t in terms(x)})
        self.ix = {t: i for i, t in enumerate(self.vocab)}
        n = len(texts)
        df = np.zeros(len(self.vocab))
        tf = np.zeros((len(self.vocab), n))
        for j, x in enumerate(texts):
            for t in terms(x):
                tf[self.ix[t], j] += 1
            for t in set(terms(x)):
                df[self.ix[t]] += 1
        self.idf = np.log(n / df)
        A = tf * self.idf[:, None]
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        r = min(rank, len(S))
        self.U, self.S = U[:, :r], S[:r]
        self.D = (Vt[:r, :].T * self.S)            # document vectors in the latent space
        self.rank = r

    def embed(self, text):
        v = np.zeros(len(self.vocab))
        for t in terms(text):
            if t in self.ix:
                v[self.ix[t]] += 1
        return (v * self.idf) @ self.U            # fold-in: q^T U (scaled like the document rows of V S)

    def score(self, query):
        return cosine_rows(self.D, self.embed(query))


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def cosine_rows(M, v):
    nv = np.linalg.norm(v)
    nm = np.linalg.norm(M, axis=1)
    out = np.zeros(len(M))
    ok = (nm > 0) & (nv > 0)
    out[ok] = (M[ok] @ v) / (nm[ok] * nv)
    return out


def ranking(scores):
    """Indices from best to worst; ties broken by position (earlier chunk first). Scores are rounded to 9 decimals
    first, so that differences in the last bits between machines (BLAS kernels) cannot reorder exact ties."""
    return sorted(range(len(scores)), key=lambda i: (-round(float(scores[i]), 9), i))


def rrf(rankings, k=60):
    s = {}
    for r in rankings:
        for pos, i in enumerate(r, 1):
            s[i] = s.get(i, 0.0) + 1.0 / (k + pos)
    return sorted(s, key=lambda i: (-s[i], i))


def first_relevant(rank, chunks, q):
    for pos, i in enumerate(rank, 1):
        if relevant(chunks[i], q):
            return pos
    return None


def recall_at(rank, chunks, q, k):
    p = first_relevant(rank, chunks, q)
    return p is not None and p <= k


def reciprocal_rank(rank, chunks, q, cutoff=10):
    p = first_relevant(rank, chunks, q)
    return 1.0 / p if p is not None and p <= cutoff else 0.0
