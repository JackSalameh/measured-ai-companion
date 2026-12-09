#!/usr/bin/env python3
"""Software check for Measured AI, Volume II: prints the versions of Python and the libraries, runs one program from
each of the three portfolio projects and compares its output with the saved expected file.
Run from the repository folder: python book2/check_setup.py   (python3 on macOS and Linux)
"""
import importlib
import pathlib
import platform
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROGRAMS = [("P1 Helpdesk Assistant", "ch10", "wb2_10_a_retrieval"),
            ("P2 signal analysis", "ch02", "wb2_2_a_window_explorer"),
            ("P3 ledger", "ch06", "wb2_6_a_reconcile")]


def main():
    print(f"Python {platform.python_version()} ({sys.executable})")
    for lib in ("numpy", "scipy", "pytest"):
        try:
            print(f"{lib} {importlib.import_module(lib).__version__}")
        except ImportError:
            print(f"{lib} NOT INSTALLED: python -m pip install -r requirements.txt")
    bad = 0
    for project, ch, prog in PROGRAMS:
        wb = HERE / ch / "workbench"
        r = subprocess.run([sys.executable, str(wb / f"{prog}.py")], capture_output=True, text=True, cwd=wb)
        want = (wb / "expected" / f"{prog}.txt").read_text(encoding="utf-8")
        ok = r.returncode == 0 and r.stdout.rstrip() == want.rstrip()
        bad += not ok
        print(f"{project:<22} {ch}/{prog}.py  {'match' if ok else 'DIFFERENT: see the Setup Guide, If something goes wrong'}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
