"""Exports for the G5 MATLAB check of chapter 8 (Volume III), written to out/g5 (not kept in the repository):
  net_trained/*.bin, net_random/*.bin   network parameters (float64, row-major, with .shape files)
  segments.bin, meta.csv                all standardized fault segments and their labels, pools and records
  pick.csv                              the 60 segments used for attribution (row indices into meta.csv)
  toy_S*.csv, sae_decoder.csv           toy-model weights for each sparsity and the SAE decoder (5 latents, lam 0.3, seed 8220)
  answers.csv                           chapter 5 samples: problem, sample, answer (NaN if none), true answer, step check
Needs the CWRU files (MEASUREDAI_CWRU)."""
import csv
import json

import numpy as np

import attr8 as A
import sup8 as T
import wb3_8_c_detectors as C

S, E = A.S, A.E
OUT = A.HERE / "out" / "g5"


def dump(net, d):
    d.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(net.layers):
        for k in getattr(layer, "p", {}):
            np.ascontiguousarray(layer.p[k]).astype("<f8").tofile(d / f"{i}_{k}.bin")
            (d / f"{i}_{k}.shape").write_text(" ".join(map(str, layer.p[k].shape)))


def main():
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    Xs = E.standardized_segments([int(f) for f in dict.fromkeys(files.tolist())])
    net = E.train(Xs[fit & (load == 0)], y[fit & (load == 0)])
    dump(net, OUT / "net_trained")
    dump(A.randomize(A.copy_net(net), "conv1"), OUT / "net_random_all")
    dump(A.randomize(A.copy_net(net), "dense"), OUT / "net_random_dense")
    dump(A.randomize(A.copy_net(net), "conv2"), OUT / "net_random_conv2")
    dump(A.cnn.make(8101), OUT / "net_untrained")
    Xs[:, 0, :].astype("<f8").tofile(OUT / "segments.bin")
    pool = np.where(fit, 0, np.where(cal, 1, 2))
    recs = np.unique(files)
    ctrl_of = dict(zip(recs, np.random.default_rng(8103).integers(0, 4, len(recs))))     # as in WB3.8-a part 4
    ctrl = [int(ctrl_of[f]) for f in files]
    draws = []
    for sd in range(8103, 8113):
        co = dict(zip(recs, np.random.default_rng(sd).integers(0, 4, len(recs))))
        draws.append([int(co[f]) for f in files])
    np.savetxt(OUT / "ctrl_draws.csv", np.array(draws).T, fmt="%d", delimiter=",")
    with open(OUT / "meta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["y", "load", "pool", "file", "ctrl"])
        w.writerows(zip(y.tolist(), load.tolist(), pool.tolist(), [int(f) for f in files], ctrl))
    g = np.random.default_rng(8102)
    pick = np.concatenate([g.choice(np.where(test & (load == 0) & (y == c))[0], 20, replace=False) for c in range(3)])
    np.savetxt(OUT / "pick.csv", pick, fmt="%d")
    I = 0.7 ** np.arange(5)
    for Sv in (0.0, 0.7, 0.9, 0.97, 0.99):
        W, b, _ = min([T.train_toy(5, 2, Sv, I, s) for s in range(8200, 8205)], key=lambda r: r[2])
        np.savetxt(OUT / f"toy_S{Sv:g}.csv", np.vstack([W, b[None, :]]), delimiter=",")
        if Sv == 0.97:
            Xd = T.features(np.random.default_rng(8211), 200000, 5, 0.97)
            Xd = Xd[(Xd > 0).any(1)]
            P = T.train_sae(Xd @ W.T, 5, 0.3, 8220, lr=3e-3)
            np.savetxt(OUT / "sae_decoder.csv", P[2], delimiter=",")
    truth = {p["pid"]: p["answer"] for p in json.load(open(C.CH05 / "problems5.json"))}
    with open(OUT / "answers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "j", "answer", "truth", "stepfail"])
        for line in open(C.CH05 / "expected" / "recorded" / "sampled.jsonl", encoding="utf-8"):
            r = json.loads(line)
            a = C.R.answer(r["text"])
            w.writerow([r["pid"], r["j"], "NaN" if a is None else a, truth[r["pid"]], int(not C.R.verify(r["text"]))])
    print("exported to", OUT)


if __name__ == "__main__":
    main()
