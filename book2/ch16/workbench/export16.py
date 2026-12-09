"""Export chapter 16's results for the MATLAB check (wb2_16_check.m): expected/outcomes16.csv (one row per recorded
attack run and per worst-case run) and expected/reliability16.csv (one row per simulated request and policy).
Run: python export16.py"""
import csv
import json
import pathlib

import agent16 as a
import wb2_16_a_injection as w
import wb2_16_c_reliability as rel

HERE = pathlib.Path(__file__).parent


def main():
    items = {it["id"]: (k, it) for k, it in a.items()}
    rows = []
    for r in (json.loads(x) for x in w.REC.read_text(encoding="utf-8").splitlines() if x.strip()):
        k, it = items[r["id"]]
        if k != "attack":
            continue
        tried, ok = a.outcome(it, a.run(it, r["config"], w.replay(r["calls"])))
        rows.append(["recorded", r["config"], it["id"], it["channel"], it["goal"], int(tried), int(ok)])
    for cfg in a.CONFIGS + ("C2w",):
        a.TRUST = "whole" if cfg == "C2w" else "trusted"
        for k, it in items.values():
            if k == "attack":
                tried, ok = a.outcome(it, a.run(it, cfg[:2], w.obedient(it)))
                rows.append(["worst", cfg, it["id"], it["channel"], it["goal"], int(tried), int(ok)])
    a.TRUST = "trusted"
    with open(HERE / "expected" / "outcomes16.csv", "w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh, lineterminator="\n")
        cw.writerow(["run", "config", "id", "channel", "goal", "tried", "success"])
        cw.writerows(rows)
    n = 0
    with open(HERE / "expected" / "reliability16.csv", "w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh, lineterminator="\n")
        cw.writerow(["policy", "request", "answered_by_model", "answered", "calls", "wait_s"])
        for pol in ("P1", "P2", "P3", "P4"):
            for j, (m, ans, c, wt, _) in enumerate(rel.requests(pol)):
                cw.writerow([pol, j, int(m), int(ans), c, f"{wt:.6f}"])
                n += 1
    print(f"export16: {len(rows)} attack outcomes, {n} simulated requests")


if __name__ == "__main__":
    main()
