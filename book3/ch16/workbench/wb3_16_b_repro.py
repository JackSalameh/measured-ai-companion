"""WB3.16-b: package the P3 month-end reconciliation and check that a stranger can reproduce it.

Part 1. Build the package (inputs, code, command, outputs with SHA-256) and check it in clean folders under
        three PYTHONHASHSEED values.
Part 2. An unstable variant whose summary lists open entries in set order: reproducible only by luck.
Part 3. A package whose input was edited after the manifest was written.
"""
import json
import pathlib
import shutil
import subprocess
import sys

import repro16 as rp

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2CH06 = SP.volume(2) / "ch06" / "workbench"
sys.path.insert(0, str(B2CH06))
import gen6  # noqa: E402

OUT = H / "out"
SEEDS = ("0", "1", "2", "3", "4", "5")


def build(name, runner_src):
    pkg = OUT / name
    if pkg.exists():
        shutil.rmtree(pkg)
    (pkg / "inputs").mkdir(parents=True)
    gen6.write()
    shutil.copy2(gen6.LEDGER, pkg / "inputs" / "ledger.csv")
    shutil.copy2(gen6.OUT / "bank_statement.csv", pkg / "inputs" / "bank_statement.csv")
    shutil.copy2(B2CH06 / "recon6.py", pkg / "recon6.py")
    (pkg / "p3_month_end.py").write_text(runner_src, encoding="utf-8")
    subprocess.run([sys.executable, "p3_month_end.py"], cwd=pkg, check=True,
                   env={"PATH": "", "PYTHONHASHSEED": "0", "LC_ALL": "C.UTF-8"})
    return pkg, rp.make_manifest(pkg, ["inputs/ledger.csv", "inputs/bank_statement.csv"],
                                 ["recon6.py", "p3_month_end.py"], ["python", "p3_month_end.py"],
                                 ["outputs/difference_report.csv", "outputs/summary.txt"])


def main():
    src = (H / "p3_month_end.py").read_text(encoding="utf-8")
    pkg, m = build("p3_package", src)
    print("Part 1. P3 month-end package")
    print(f"  files in manifest: {len(m['inputs'])} inputs, {len(m['code'])} code, {len(m['outputs'])} outputs; "
          f"command: {' '.join(m['command'])}")
    rows = sum(1 for _ in open(pkg / "outputs" / "difference_report.csv", encoding="utf-8")) - 1
    print(f"  difference report: {rows} rows")
    probs, det = rp.check(pkg, SEEDS)
    print(f"  clean runs: {len(det)}, problems: {len(probs)}")
    unstable = src.replace('''    for rule in sorted(report):
        f.write(f"{rule}: {report[rule]}\\n")''', '''    for rule in sorted(report):
        f.write(f"{rule}: {report[rule]}\\n")
    refs = {r[1] for r in rows if r[1]}
    f.write("open entries: " + ",".join(refs) + "\\n")''')
    assert unstable != src
    pkg2, _ = build("p3_package_unstable", unstable)
    probs2, det2 = rp.check(pkg2, SEEDS)
    bad = [s for s, d in det2 if d]
    print("Part 2. Unstable variant (open entries written in set order)")
    print(f"  clean runs: {len(det2)}, runs that differ from the manifest: {len(bad)} "
          f"(PYTHONHASHSEED {', '.join(bad)})")
    print(f"  differing file: {sorted({x for s, d in det2 for x in d})}")
    pkg3 = OUT / "p3_package_edited"
    if pkg3.exists():
        shutil.rmtree(pkg3)
    shutil.copytree(pkg, pkg3)
    f = pkg3 / "inputs" / "bank_statement.csv"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    bid, vd, ref, amt = lines[10].rstrip("\n").split(",")          # one bank line, B0010
    lines[10] = f"{bid},{vd},{ref},{float(amt) + 0.04:.2f}\n"     # four cents changed after the manifest was written
    f.write_text("".join(lines), encoding="utf-8")
    print(f"Part 3. Input edited after the manifest ({bid}: {amt} -> {float(amt) + 0.04:.2f})")
    probs3, _ = rp.check(pkg3, ("0",))
    print(f"  problems: {probs3}")
    shutil.rmtree(pkg2)
    shutil.rmtree(pkg3)
    man = json.loads((pkg / "manifest.json").read_text())
    print(f"  manifest digests: ledger {man['inputs']['inputs/ledger.csv'][:12]}, "
          f"report {man['outputs']['outputs/difference_report.csv'][:12]}")


if __name__ == "__main__":
    main()
