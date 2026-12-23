"""Exports for the G5 MATLAB check of chapter 7 (Volume III): out/g5/*.csv and *.bin.
  pools.csv      file, location index, load, position, n, pool (0 fit, 1 cal, 2 test) for every fault segment
  probs.csv      13-feature forest probabilities, trained at load a in {0, 3}: a, pool, row, p_IR, p_B, p_OR, y
  net/*.bin      the trained 1-D network (float64, row-major) and the standardized test segments
  fc_errors.csv  chapter 6 rolling forecasts (snaive, hw_h24, ar24): series, method, h, origin, point, y
Run after wb3_7_a_shift_conformal.py (which saves out/net_load0.npz)."""
import csv

import numpy as np

import drift7 as D
import edge7 as E
import forecast6 as F
import shift7 as S

OUT = S.HERE / "out" / "g5"


def main():
    (OUT / "net").mkdir(parents=True, exist_ok=True)
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    pool = np.where(fit, 0, np.where(cal, 1, 2))
    with open(OUT / "pools.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "y", "load", "pos", "n", "pool"])
        w.writerows(zip(files, y, load, pos, n, pool))
    with open(OUT / "probs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "pool", "row", "p0", "p1", "p2", "y"])
        for a in (0, 3):
            tr = fit & (load == a)
            rows = np.where(cal | test)[0]
            P = S.forest_scores(X[tr], y[tr], X[rows], S.ALL)
            for r, p in zip(rows, P):
                w.writerow([a, pool[r], r, f"{p[0]:.17g}", f"{p[1]:.17g}", f"{p[2]:.17g}", y[r]])
    z = np.load(S.HERE / "out" / "net_load0.npz")
    for k in z.files:
        z[k].astype("<f8").tofile(OUT / "net" / f"{k}.bin")
        (OUT / "net" / f"{k}.shape").write_text(" ".join(map(str, z[k].shape)))
    Xs = E.standardized_segments([int(f) for f in dict.fromkeys(files.tolist())])
    Xs[test, 0, :].astype("<f8").tofile(OUT / "net" / "test_segments.bin")
    Xs[fit & (load == 0), 0, :].astype("<f8").tofile(OUT / "net" / "train_segments.bin")
    np.savetxt(OUT / "net" / "test_meta.csv", np.column_stack([y[test], load[test]]), fmt="%d", delimiter=",")
    Sy = F.make_series()
    rows = F.rolling(Sy, {m: F.SYN_METHODS[m] for m in ("snaive", "hw_h24", "ar24")}, F.ORIGINS, F.H)
    with open(OUT / "fc_errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "method", "h", "origin", "point", "y"])
        for r in rows:
            w.writerow([r["series"], r["method"], r["h"], r["origin"], f"{r['point']:.17g}", f"{Sy[r['series']][r['origin'] + r['h'] - 1]:.17g}"])
    C, _ = D.ims()
    with open(OUT / "ims.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(C))
        w.writerows(zip(*[[f"{v:.17g}" for v in C[k]] for k in C]))
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
