"""Export one row per candidate and test (WB2.13-a) for the MATLAB check wb2_13_check.m.
Writes expected/results13.csv: prompt, seed, test index, expected decision, passed (0/1). Run: python export13.py"""
import csv
import pathlib

import spec13
import wb2_13_a_spec as a

HERE = pathlib.Path(__file__).parent


def main():
    res = a.evaluate()
    with open(HERE / "expected" / "results13.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["prompt", "seed", "test", "expected", "passed"])
        for r in res:
            for i, ((_, _, want), ok) in enumerate(zip(spec13.TESTS, r["passed"]), 1):
                w.writerow([r["prompt"], r["seed"], i, want, int(ok)])
    print(f"export13: {len(res)} candidates x {len(spec13.TESTS)} tests")


if __name__ == "__main__":
    main()
