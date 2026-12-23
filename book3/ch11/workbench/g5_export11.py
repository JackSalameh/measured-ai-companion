"""Export for the G5 MATLAB check of chapter 11: the two bundles' files, the online decisions and truth."""
import csv
import pathlib
import tempfile

import release11 as rel
import wb3_11_a_release as A

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "g5"


def main():
    (tx, ty), (fx, fy), (vx, vy) = A.split()
    root = pathlib.Path(tempfile.mkdtemp())
    store, live = rel.Store(root / "s"), root / "live"
    ids = {}
    for tag, prompt, cfg in (("v1", A.PROMPT_V1, {"rule": "agree", "threshold": None}),
                             ("v2", A.PROMPT_V2, {"rule": "threshold", "threshold": 0.60})):
        files = A.build(tx, ty, prompt, cfg)
        d = OUT / f"bundle_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        for n, b in files.items():
            (d / n).write_bytes(b)
        ids[tag], _ = store.put(files)
    with (OUT / "decisions11.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "i", "truth", "v1", "v2"])
        for sname, X, Y in (("online", vx, vy), ("offline", fx, fy)):
            outs = {}
            for tag in ("v1", "v2"):
                rel.deploy(store, ids[tag], live)
                outs[tag] = [o["queue"] for o in rel.run(live, X)[0]]
            for i, y in enumerate(Y):
                w.writerow([sname, i, y, outs["v1"][i], outs["v2"][i]])
    (OUT / "bundle_ids.txt").write_text(f"v1 {ids['v1']}\nv2 {ids['v2']}\n")
    print("exported", ids)


if __name__ == "__main__":
    main()
