"""P1 milestone: the ticket classifier rebuilt as a pipeline and scored by grouped cross-validation.

The series tickets (Volume I) come from 32 sentence templates with numbers, months and countries filled
in, and 18 tickets are resubmissions with identical text. A random split puts tickets of the same
template on both sides, so a model can score well by recognizing the template. Grouping the folds by
template asks the honest question: how does the classifier do on wordings it has never seen?

Pipeline: vocabulary learned from the training part only -> word counts -> multinomial naive Bayes
(add-one smoothing). Compared on the same folds with the Volume I 1-nearest-neighbor router (word
overlap, chapter 5) and the hand-written rules v2 (chapter 1), which learn nothing from the folds.
Scores: accuracy and balanced accuracy (mean of the per-queue recalls), mean ± SD over 5 folds.
Run:  python p1_pipeline.py
"""
import csv
import math
import re
import sys
from collections import Counter

import numpy as np

import mlkit as mk

ROOT = mk.DATA.parent.parent
VOL1 = next(p for p in (ROOT / "books" / "book1-foundations", ROOT / "book1") if p.is_dir())
sys.path.insert(0, str(VOL1 / "ch01" / "workbench"))
import gen_tickets  # noqa: E402  (from workbench/data, already on the path through mlkit)
import wb1_1_a_rules_or_learning as rules  # noqa: E402

SEED = 2103
K = 5
QUEUES = ("billing", "login", "shipping", "other")


def words(t):                       # same tokenizer as Volume I, chapter 3
    return [w.strip("?.,!").lower() for w in t.split()]


def template_of(text):
    for q, ts in gen_tickets.TEMPLATES.items():
        for i, t in enumerate(ts):
            pattern = re.escape(t)
            for slot in ("n", "month", "country", "k"):
                pattern = pattern.replace(re.escape("{" + slot + "}"), ".+?")
            if re.fullmatch(pattern, text):
                return f"{q}-{i}"
    raise ValueError(text)


class NaiveBayes:
    """Multinomial naive Bayes on word counts; the vocabulary and all counts come from fit()."""
    def fit(self, texts, labels):
        self.vocab = sorted({w for t in texts for w in words(t)})
        self.prior, self.like = {}, {}
        for q in QUEUES:
            docs = [t for t, l in zip(texts, labels) if l == q]
            c = Counter(w for t in docs for w in words(t))
            total = sum(c.values()) + len(self.vocab)
            self.prior[q] = math.log((len(docs) + 1) / (len(texts) + len(QUEUES)))
            self.like[q] = {w: math.log((c[w] + 1) / total) for w in self.vocab}
        return self

    def predict(self, text):
        ws = [w for w in words(text) if w in self.like[QUEUES[0]]]   # unknown words are ignored
        return max(QUEUES, key=lambda q: (self.prior[q] + sum(self.like[q][w] for w in ws), -QUEUES.index(q)))


class NearestNeighbor:
    """Volume I's 1-NN router: the queue of the most similar training ticket by word overlap (Jaccard)."""
    def fit(self, texts, labels):
        self.memory = [(set(words(t)), l) for t, l in zip(texts, labels)]
        return self

    def predict(self, text):
        w = set(words(text))
        return max(self.memory, key=lambda m: len(w & m[0]) / len(w | m[0]))[1]   # ties: first in memory


class Majority:
    def fit(self, texts, labels):
        self.q = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, text):
        return self.q


class Rules:
    def fit(self, texts, labels):
        return self

    def predict(self, text):
        return rules.route(text, rules.RULES_V2)


def fold_scores(y, yhat):
    acc = float(np.mean(y == yhat))
    recalls = [float(np.mean(yhat[y == q] == q)) for q in QUEUES if (y == q).any()]
    return {"acc": acc, "bal": float(np.mean(recalls))}


def evaluate(make, texts, y, splits):
    out = []
    for tr, te in splits:
        m = make().fit([texts[i] for i in tr], [y[i] for i in tr])
        yhat = np.array([m.predict(texts[i]) for i in te])
        out.append(fold_scores(y[te], yhat))
    return out


def load():
    rows = list(csv.DictReader((mk.DATA / "out" / "tickets.csv").open(encoding="utf-8")))
    texts = [r["text"] for r in rows]
    y = np.array([r["queue"] for r in rows])
    groups = np.array([template_of(t) for t in texts])
    return texts, y, groups


def main():
    texts, y, groups = load()
    print(f"P1 milestone: {len(texts)} tickets, {len(set(groups.tolist()))} templates, "
          f"{len(set(texts))} distinct texts")
    splits = {"random 5-fold": mk.kfold(len(y), K, SEED), "grouped by template": mk.group_kfold(groups, K, SEED)}
    shared = {}
    for name, sp in splits.items():
        shared[name] = sum(g in set(groups[tr].tolist()) for tr, te in sp for g in groups[te].tolist()) / len(y)
    print(f"  {'classifier':<16}{'split':<22}{'accuracy':>16}{'balanced':>16}")
    models = {"naive Bayes": NaiveBayes, "1-NN (Vol. I)": NearestNeighbor, "rules v2": Rules, "majority": Majority}
    for mname, make in models.items():
        for sname, sp in splits.items():
            f = evaluate(make, texts, y, sp)
            print(f"  {mname:<16}{sname:<22}{mk.summary(f, 'acc'):>16}{mk.summary(f, 'bal'):>16}")
    for sname in splits:
        print(f"  test tickets whose template is also in training, {sname}: {shared[sname]:.3f}")


if __name__ == "__main__":
    main()
