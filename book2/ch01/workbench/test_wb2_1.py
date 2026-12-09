"""Tests for the chapter 1 Workbench (Volume II)."""
import hashlib
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import escalations as es
import make_escalations as me
import mlkit as mk

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


def test_dataset_is_reproducible():
    me.write()
    digest = hashlib.sha256((HERE / "out" / "escalations.csv").read_bytes()).hexdigest()
    assert digest == (HERE / "expected" / "escalations.sha256").read_text().split()[0]


@pytest.mark.parametrize("name", ["wb2_1_a_leakage_lab", "wb2_1_b_split_chooser", "ex1_trees", "p1_pipeline", "ex1_lab_answers"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_splitters_partition_and_respect_structure():
    X, y, _, groups, days = es.load()
    n = len(y)
    for splits in (mk.kfold(n, 5, 1), mk.stratified_kfold(y, 5, 1), mk.group_kfold(groups, 5, 1)):
        tests = np.concatenate([te for _, te in splits])
        assert sorted(tests.tolist()) == list(range(n))                 # every row tested exactly once
        for tr, te in splits:
            assert not set(tr.tolist()) & set(te.tolist())
    for tr, te in mk.group_kfold(groups, 5, 1):
        assert not set(groups[tr].tolist()) & set(groups[te].tolist())  # no customer on both sides
    for tr, te in mk.stratified_kfold(y, 5, 1):
        assert abs(y[te].mean() - y.mean()) < 0.01
    for tr, te in mk.time_splits(days, 5):
        assert days[tr].max() <= days[te].min()                          # never train on the future


def test_pipeline_fits_on_training_rows_only():
    X = np.array([[0.0], [2.0], [100.0]])
    s = mk.Scaler().fit(X[:2])
    assert s.mu[0] == 1.0 and s.sd[0] == 1.0


def test_logistic_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y, *_ = es.load()
    Z = mk.Scaler().fit(X).transform(X)
    ours = mk.Logistic(l2=1.0).fit(Z, y).predict_proba(Z)
    theirs = sk.LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(Z, y).predict_proba(Z)[:, 1]
    assert np.max(np.abs(ours - theirs)) < 1e-5


def test_tree_matches_scikit_learn_on_shallow_trees():
    sk = pytest.importorskip("sklearn.tree")
    X, y, *_ = es.load()
    for depth in (1, 2, 3):
        ours = mk.Tree(depth, 1).fit(X, y).predict_proba(X)
        theirs = sk.DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y).predict_proba(X)[:, 1]
        assert np.max(np.abs(ours - theirs)) < 1e-12


def test_boosting_first_round_is_the_base_rate_log_odds():
    X, y, *_ = es.load()
    b = mk.Boosting(1, 0.1, 1, 10).fit(X, y)
    p = y.mean()
    assert abs(b.f0 - np.log(p / (1 - p))) < 1e-12
