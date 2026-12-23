"""Export inputs for the MATLAB cross-check (G5) of chapter 9: workloads, simulator results, cascade predictions."""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve9 as sv  # noqa: E402
import wb3_9_a_serving as A  # noqa: E402  (runs the script; its outputs are not needed here)

OUT = HERE / "g5"
OUT.mkdir(exist_ok=True)
rows = []
for lam in (0.4, 0.7, 0.9):
    w = sv.workload(A.N, lam, 9001, **A.WORK)
    np.savetxt(OUT / f"work_{int(lam * 10)}.csv", [[r.arrival, r.prompt, r.out] for r in w], delimiter=",", fmt="%.10f")
    for sc in ("static", "continuous"):
        m = sv.metrics(sv.simulate(w, sc, B=16, cost=A.COST), A.SLO_TTFT, A.SLO_TPOT)
        rows.append([lam, sc, m["tok_per_s"], m["ttft50"], m["ttft99"], m["tpot50"], m["tpot99"], m["attain"]])
with open(OUT / "sim_python.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("cost", A.COST)

sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
sys.path.insert(0, str(SP.volume(2) / "ch01" / "workbench"))
import p1_pipeline as p1  # noqa: E402

texts, y, groups = p1.load()
Q = p1.QUEUES
for tag, sp in (("random", p1.mk.kfold(len(y), p1.K, p1.SEED)), ("grouped", p1.mk.group_kfold(groups, p1.K, p1.SEED))):
    out = []
    for tr, te in sp:
        m = p1.NaiveBayes().fit([texts[i] for i in tr], [y[i] for i in tr])
        for i in te:
            ws = [w for w in p1.words(texts[i]) if w in m.like[Q[0]]]
            s = [m.prior[q] + sum(m.like[q][w] for w in ws) for q in Q]   # log scores; MATLAB forms the posterior
            out.append([Q.index(y[i]), Q.index(p1.Rules().predict(texts[i]))] + s)
    np.savetxt(OUT / f"tickets_{tag}.csv", out, delimiter=",", fmt="%.12g")
print("tickets exported")
