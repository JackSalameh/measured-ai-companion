#!/usr/bin/env python3
"""WB3.18-a  Portfolio runner v3: runs the test file of every Workbench of the three volumes with pytest and
prints one line per chapter and one total per volume, with how many of its checks pass, fail or are skipped.
It does not run its own folder (chapter 18 of Volume III); run that folder's tests directly.
Each test file reruns the chapter's apps and compares their output with the saved files in its expected/ folder,
so a full set of passes means the whole series reproduces on this computer. Checks that need the public bearing
data (Volume II chapters 3 and 4) are skipped when the data has not been downloaded with get_cwru.py and named in
MEASUREDAI_CWRU, so a skipped check is one that has not run, not one that failed.

Run from the repository: python wb3_18_a_portfolio_runner.py            (all three volumes)
                         python wb3_18_a_portfolio_runner.py --volume 3 (one volume)
Needs the companion requirements (pytest, numpy, scipy, matplotlib, scikit-learn, reportlab, pypdf) and Git.
"""
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(next(q for q in HERE.parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402

SELF = HERE.parent


def parse_counts(stdout):
    """Counts from pytest's last summary line, e.g. '12 passed, 1 skipped in 3.2s'; an empty run counts nothing."""
    lines = [l for l in stdout.strip().splitlines() if re.search(r"\d+ (passed|failed|skipped|error)", l)]
    if not lines:
        return {}
    return {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", lines[-1])}


def test_dirs(volume):
    root = SP.volume(volume)
    out = []
    for ch in sorted(root.glob("ch[0-9][0-9]*")):
        for d in sorted({p.parent for p in ch.rglob("test_*.py")}):
            if d == SELF or "__pycache__" in d.parts:
                continue
            out.append((ch.name, d))
    return out


def run_dir(d):
    tests = sorted(str(p) for p in d.glob("test_*.py"))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
                       capture_output=True, text=True, cwd=d, env=env)
    return judge_run(r.returncode, r.stdout)


def judge_run(returncode, stdout):
    """Counts of one folder's run. A run that ends in an error or prints no counts (pytest missing, a crash during
    collection) counts as one failure, so that it can never pass as 'nothing failed'."""
    c = parse_counts(stdout)
    bad = c.get("failed", 0) + c.get("error", 0) + c.get("errors", 0)
    if not c or (returncode not in (0, 5) and bad == 0):
        c["error"] = c.get("error", 0) + 1
    return c


def main(volumes):
    grand = {"passed": 0, "bad": 0, "skipped": 0, "dirs": 0}
    print(f"WB3.18-a  Portfolio runner v3: Volumes {', '.join(map(str, volumes))}")
    print(f"  {'volume':<8}{'chapter':<10}{'passed':>8}{'failed':>8}{'skipped':>9}")
    for v in volumes:
        tot = {"passed": 0, "bad": 0, "skipped": 0}
        dirs = test_dirs(v)
        for ch, d in dirs:
            c = run_dir(d)
            bad = c.get("failed", 0) + c.get("error", 0) + c.get("errors", 0)
            print(f"  {v:<8}{ch:<10}{c.get('passed', 0):>8}{bad:>8}{c.get('skipped', 0):>9}")
            tot["passed"] += c.get("passed", 0)
            tot["bad"] += bad
            tot["skipped"] += c.get("skipped", 0)
        print(f"  Volume {v} total ({len(dirs)} folders): passed {tot['passed']}, failed {tot['bad']}, skipped {tot['skipped']}")
        for k in ("passed", "bad", "skipped"):
            grand[k] += tot[k]
        grand["dirs"] += len(dirs)
    print(f"  series total ({grand['dirs']} folders): passed {grand['passed']}, failed {grand['bad']}, "
          f"skipped {grand['skipped']}")
    print("the series reproduces on this computer" if grand["bad"] == 0
          else f"{grand['bad']} checks fail: rerun that chapter's tests to see which")
    return grand["bad"]


if __name__ == "__main__":
    vols = [int(sys.argv[sys.argv.index("--volume") + 1])] if "--volume" in sys.argv else [1, 2, 3]
    sys.exit(1 if main(vols) else 0)
