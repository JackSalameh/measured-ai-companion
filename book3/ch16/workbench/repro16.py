"""WB3.16-b reproducibility checker (chapter 16, Volume III).

A package is a folder with a manifest.json: every input and code file with its SHA-256, the command to run, the
Python version it was made with, and every output with its SHA-256. The checker copies the package (without its
outputs) to a new empty folder, checks the inputs and code against the manifest, runs the command there with a
minimal environment, and compares each output byte for byte with the manifest. It can run the command several
times with different PYTHONHASHSEED values, which exposes results that depend on the iteration order of sets of
strings (dict order follows insertion and does not depend on the seed; seed 0 turns hash randomization off).
The manifest records the Python version; the checker reports it but does not enforce it.
"""
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile

from evlog16 import sha256_file


def make_manifest(pkg, inputs, code, command, outputs):
    pkg = pathlib.Path(pkg)
    m = {"command": command, "python": platform.python_version(),
         "inputs": {p: sha256_file(pkg / p) for p in inputs},
         "code": {p: sha256_file(pkg / p) for p in code},
         "outputs": {p: sha256_file(pkg / p) for p in outputs}}
    (pkg / "manifest.json").write_text(json.dumps(m, indent=1, sort_keys=True), encoding="utf-8")
    return m


def check(pkg, hash_seeds=("0",)):
    """Return (problems, details). details lists, per run, the outputs that differ."""
    pkg = pathlib.Path(pkg)
    m = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    problems, details = [], []
    for kind in ("inputs", "code"):
        for p, h in m[kind].items():
            f = pkg / p
            if not f.exists():
                problems.append(f"{kind[:-1] if kind == 'inputs' else 'code'} {p} missing")
            elif sha256_file(f) != h:
                problems.append(f"{'input' if kind == 'inputs' else 'code'} {p} differs from the manifest")
    if problems:
        return problems, details
    for seed in hash_seeds:
        with tempfile.TemporaryDirectory() as tmp:
            for p in list(m["inputs"]) + list(m["code"]):
                (pathlib.Path(tmp) / p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pkg / p, pathlib.Path(tmp) / p)
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": seed, "LC_ALL": "C.UTF-8"}
            cmd = [sys.executable if c == "python" else c for c in m["command"]]
            r = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                problems.append(f"run with PYTHONHASHSEED={seed}: exit code {r.returncode}")
                continue
            diff = []
            for p, h in m["outputs"].items():
                f = pathlib.Path(tmp) / p
                if not f.exists():
                    diff.append(f"{p} not produced")
                elif sha256_file(f) != h:
                    diff.append(f"{p} differs")
            details.append((seed, diff))
            if diff:
                problems.append(f"run with PYTHONHASHSEED={seed}: " + "; ".join(diff))
    return problems, details
