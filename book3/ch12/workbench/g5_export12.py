"""Export for the G5 MATLAB check of chapter 12: P1 rule scores with templates, chapter 5 sample scores with
problems, the five systems' per-problem scores, and the evidence files named by the two assurance cases."""
import csv
import json
import pathlib
import shutil

import numpy as np

import ch5systems12 as c5
import wb3_12_a_stats as A

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "g5"


def main():
    OUT.mkdir(exist_ok=True)
    texts, y, groups = A.p1.load()
    s = [float(A.p1.Rules().predict(t) == q) for t, q in zip(texts, y)]
    with (OUT / "p1_scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "cluster"])
        ids = {g: i for i, g in enumerate(sorted(set(groups)))}
        for a, g in zip(s, groups):
            w.writerow([a, ids[g]])
    pids, templ, sysd, sr = c5.systems()
    with (OUT / "c5_samples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "cluster"])
        for p, x in sr:
            w.writerow([x, p])
    with (OUT / "c5_systems.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(sysd))
        for row in zip(*sysd.values()):
            w.writerow([f"{v:.12f}" for v in row])
    lines = []
    for name in ("case_p1.json", "case_p2.json"):
        case = json.loads((HERE / "expected" / name).read_text(encoding="utf-8"))
        for n in case["nodes"]:
            if n["type"] == "solution":
                ev = n["evidence"]
                dst = OUT / "evidence" / pathlib.Path(ev["path"]).name
                dst.parent.mkdir(exist_ok=True)
                shutil.copy(A.SP.at(ev["path"]), dst)
                lines.append(f"{name},{n['id']},{dst.name},{ev['sha256']}")
    (OUT / "evidence_digests.csv").write_text("case,node,file,sha256\n" + "\n".join(lines) + "\n")
    print("exported")


if __name__ == "__main__":
    main()
