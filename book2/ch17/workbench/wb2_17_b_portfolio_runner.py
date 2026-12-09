#!/usr/bin/env python3
"""WB2.17-b  Portfolio runner v2: runs the test file of every Workbench of Volume II (chapters 1 to 16) with pytest
and prints one table, grouped by the volume's three projects, with how many apps each chapter has and how many
of its checks pass, fail or are skipped. Each test file reruns the chapter's apps and compares their output with
the saved files in its expected/ folder, so a full row of passes means the chapter reproduces on this computer.
Checks that need the public bearing data of chapters 3 to 5 are skipped when the data is not downloaded.

Needs pytest, numpy and scipy (requirements of the companion repository), and Git for chapter 13.
Run: python wb2_17_b_portfolio_runner.py
"""
import pathlib
import re
import subprocess
import sys

BOOK = pathlib.Path(__file__).resolve().parents[2]
PROJECT = {"P1": "Helpdesk Assistant", "P2": "signal analysis", "P3": "ledger", "-": "shared foundations"}
THREAD = {"ch01": "P1", "ch02": "P2", "ch03": "P2", "ch04": "P2", "ch05": "P2", "ch06": "P3", "ch07": "-",
          "ch08": "-", "ch09": "P1", "ch10": "P1", "ch11": "P3", "ch12": "P1", "ch13": "P1", "ch14": "P1",
          "ch15": "P1", "ch16": "P1"}


def run_chapter(wb):
    tests = sorted(wb.glob("test_*.py"))
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, tests)],
                         capture_output=True, text=True, cwd=wb, env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"}).stdout
    last = out.strip().splitlines()[-1] if out.strip() else ""
    return {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|error)", last)}


def main():
    rows = []
    for ch in sorted(BOOK.glob("ch[0-9][0-9]")):
        wb = ch / "workbench"
        if ch.name == "ch17" or not wb.is_dir():
            continue
        rows.append((ch.name, len(list(wb.glob("wb2_*.py"))), run_chapter(wb)))
    print(f"WB2.17-b  Portfolio runner v2: {len(rows)} chapters")
    print(f"  {'project':<32}{'chapter':<9}{'apps':>5}{'passed':>8}{'failed':>8}{'skipped':>9}")
    tot = {"apps": 0, "passed": 0, "bad": 0, "skipped": 0}
    for p, name in PROJECT.items():
        for ch, apps, c in rows:
            if THREAD[ch] != p:
                continue
            bad = c.get("failed", 0) + c.get("error", 0)
            print(f"  {p + ' ' + name:<32}{ch:<9}{apps:>5}{c.get('passed', 0):>8}{bad:>8}{c.get('skipped', 0):>9}")
            tot["apps"] += apps
            tot["passed"] += c.get("passed", 0)
            tot["bad"] += bad
            tot["skipped"] += c.get("skipped", 0)
    print(f"  {'total':<32}{'':<9}{tot['apps']:>5}{tot['passed']:>8}{tot['bad']:>8}{tot['skipped']:>9}")
    print("all chapters reproduce" if tot["bad"] == 0 else f"{tot['bad']} checks fail: rerun that chapter's tests to see which")
    return tot["bad"]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
