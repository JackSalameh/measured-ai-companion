"""P1 milestone (chapter 4, Volume III): should the helpdesk triage be fine-tuned?

The tiny transformer of this chapter is trained from scratch on the tickets (words as tokens, vocabulary from
the training folds only, unknown words mapped to one token, padded or cut to 12 words) and scored on exactly
the folds of the Volume II P1 milestone (chapter 1, p1_pipeline.py, seed 2103): random 5-fold and grouped by
template. The Volume II classifiers are scored again on the same folds for comparison.
Seeds 4901 onward. Run: python p1_tune.py (about 15 s)."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
sys.path.insert(0, str(SP.volume(2) / "ch01" / "workbench"))
import p1_pipeline as p1  # noqa: E402
import trainkit as tk  # noqa: E402

L = 12


class TinyTransformer:
    seed = 4901

    def fit(self, texts, labels):
        self.vocab = {w: i + 2 for i, w in enumerate(sorted({w for t in texts for w in p1.words(t)}))}   # 0 pad, 1 unknown
        X = self.encode(texts)
        y = np.array([p1.QUEUES.index(q) for q in labels])
        TinyTransformer.seed += 1
        self.m = tk.Model(len(self.vocab) + 2, L, 16, 32, TinyTransformer.seed)
        self.m.add_head("q", len(p1.QUEUES))
        tk.train(self.m, "q", X, y, "full", 1500, 3e-3, 32, TinyTransformer.seed + 500)
        return self

    def encode(self, texts):
        X = np.zeros((len(texts), L), dtype=int)
        for i, t in enumerate(texts):
            ids = [self.vocab.get(w, 1) for w in p1.words(t)][:L]
            X[i, :len(ids)] = ids
        return X

    def predict(self, text):
        return p1.QUEUES[int(self.m.forward(self.encode([text]), "q")[0].argmax())]


texts, y, groups = p1.load()
splits = {"random 5-fold": p1.mk.kfold(len(y), p1.K, p1.SEED), "grouped by template": p1.mk.group_kfold(groups, p1.K, p1.SEED)}
print(f"P1: {len(texts)} tickets, {len(set(groups.tolist()))} templates; folds of Volume II chapter 1 (seed {p1.SEED})")
print(f"  {'classifier':<18}{'split':<22}{'accuracy':>16}{'balanced':>16}")
for name, make in (("tiny transformer", TinyTransformer), ("naive Bayes", p1.NaiveBayes), ("1-NN (Vol. I)", p1.NearestNeighbor), ("rules v2", p1.Rules)):
    for sname, sp in splits.items():
        f = p1.evaluate(make, texts, y, sp)
        print(f"  {name:<18}{sname:<22}{p1.mk.summary(f, 'acc'):>16}{p1.mk.summary(f, 'bal'):>16}")
g = splits["grouped by template"]
print("grouped folds: training tickets " + ", ".join(str(len(tr)) for tr, te in g)
      + "; training templates " + ", ".join(str(len(set(groups[tr].tolist()))) for tr, te in g))
m = TinyTransformer().fit(texts, list(y))
print(f"tiny transformer trained on all tickets: {m.m.count('encoder') + m.m.count('q')} parameters, vocabulary {len(m.vocab)} words")
