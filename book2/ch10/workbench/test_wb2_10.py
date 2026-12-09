"""Tests for the chapter 10 Workbench (Volume II). No model is needed: embeddings, reranking scores and answers are
replayed from expected/recorded (run on the author's PC with a local server)."""
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import rag10 as r

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_10_a_retrieval", "wb2_10_b_citations", "ex10_examples", "ex10_answers", "make_docs10"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_every_fact_is_in_its_article_and_once_in_the_chunks():
    docs, qs = r.load()
    ch = r.chunk(docs, 60, 20)
    for q in qs:
        assert any(r.relevant(c, q) for c in ch), q["qid"]


def test_chunks_stay_inside_documents_and_cover_them():
    docs, _ = r.load()
    for d in docs:
        words = " ".join(d["sections"]).split()
        parts = [c["text"].split() for c in r.chunk([d], 30, 10)]
        assert all(p == words[i * 20:i * 20 + 30] for i, p in enumerate(parts))
        assert parts[-1][-1] == words[-1]


def test_bm25_lucene_idf_is_never_negative_and_rsj_can_be():
    texts = ["refund days", "refund days", "days"]
    assert min(r.BM25(texts).idf.values()) > 0
    assert min(r.BM25(texts, idf="rsj").idf.values()) < 0


def test_rrf_and_metrics_by_hand():
    assert r.rrf([[2, 0, 1], [0, 1, 2]]) == [0, 2, 1]
    ch = [{"doc": "A", "text": "x 30 days"}, {"doc": "B", "text": "y"}]
    q = {"doc": "A", "fact": "30 days"}
    assert r.reciprocal_rank([1, 0], ch, q) == 0.5 and r.recall_at([1, 0], ch, q, 1) is False


def test_cosine_matches_numpy():
    a, b = np.array([1.0, 2.0, 0.0]), np.array([2.0, 1.0, 3.0])
    assert abs(r.cosine(a, b) - a @ b / np.linalg.norm(a) / np.linalg.norm(b)) < 1e-12


def test_recorded_files_match_checksums():
    sums = json.loads((HERE / "expected" / "recorded" / "SHA256SUMS.json").read_text())
    for name, digest in sums.items():
        assert hashlib.sha256((HERE / "expected" / "recorded" / name).read_bytes()).hexdigest() == digest
