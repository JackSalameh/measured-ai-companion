"""Export one row per recorded attempt (both harnesses) for the MATLAB check (wb2_12_check.m), so that the counts,
the McNemar tests and the token totals of WB2.12-a are recomputed independently of wb2_12_a_loop.py.
Writes expected/attempts12.csv. Run: python export12.py
"""
import csv
import pathlib

import agent12 as a
import wb2_12_a_loop as w

HERE = pathlib.Path(__file__).parent


def main():
    wf = {t["id"]: a.workflow(t) for t in a.TASKS}
    out = []
    for h in (1, 2):
        _, tasks, runs = w.replay(h)
        for (tid, att), r in sorted(runs.items()):
            out.append([h, tid, att, int(r["verified"]), len(r["steps"]), r["tokens"], r["stop"],
                        f"{r['self_check']:.6f}", int(wf[tid]["verified"])])
    with open(HERE / "expected" / "attempts12.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["harness", "task", "attempt", "verified", "calls", "tokens", "stop", "p_yes", "workflow_verified"])
        wr.writerows(out)
    print(f"export12: {len(out)} attempts")


if __name__ == "__main__":
    main()
