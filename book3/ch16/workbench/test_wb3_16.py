"""Tests for chapter 16 (Volume III)."""
import copy
import hashlib
import json
import pathlib
import subprocess
import sys

import evlog16 as ev
import repro16 as rp

H = pathlib.Path(__file__).resolve().parent


def small(tmp):
    f = tmp / "a.txt"
    f.write_text("alpha\n")
    log = []
    ev.append(log, "t1", "x", "one", [f], root=tmp)
    ev.append(log, "t2", "y", "two")
    ev.append(log, "t3", "z", "three", tool={"model": "m", "temperature": 0})
    return log, f


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "b.bin"
    f.write_bytes(b"abc")
    assert ev.sha256_file(f) == hashlib.sha256(b"abc").hexdigest() == \
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"   # FIPS 180-4 example "abc"


def test_chain_detects_edits_deletions_reorders(tmp_path):
    log, _ = small(tmp_path)
    assert ev.verify(log, head=log[-1]["hash"], root=tmp_path) == []
    for i in range(3):
        t = copy.deepcopy(log)
        t[i]["actor"] += "!"
        assert ev.verify(t)
        t = copy.deepcopy(log)
        del t[i]
        assert ev.verify(t, head=log[-1]["hash"])
    t = copy.deepcopy(log)
    t[0], t[1] = t[1], t[0]
    assert ev.verify(t)


def test_truncation_needs_the_head(tmp_path):
    log, _ = small(tmp_path)
    assert ev.verify(log[:-1]) == []
    assert ev.verify(log[:-1], head=log[-1]["hash"])


def test_artifact_change_detected(tmp_path):
    log, f = small(tmp_path)
    f.write_text("alpha!\n")
    assert any("changed" in e for e in ev.verify(log, root=tmp_path))
    f.unlink()
    assert any("missing" in e for e in ev.verify(log, root=tmp_path))


def test_save_load_round_trip(tmp_path):
    log, _ = small(tmp_path)
    ev.save(log, tmp_path / "l.jsonl")
    assert ev.load(tmp_path / "l.jsonl") == log


def test_reproducibility_checker(tmp_path):
    (tmp_path / "in.txt").write_text("3\n1\n2\n")
    (tmp_path / "job.py").write_text("import pathlib\n"
                                     "x = sorted(pathlib.Path('in.txt').read_text().split())\n"
                                     "pathlib.Path('out.txt').write_text(','.join(x))\n")
    subprocess.run([sys.executable, "job.py"], cwd=tmp_path, check=True)
    rp.make_manifest(tmp_path, ["in.txt"], ["job.py"], ["python", "job.py"], ["out.txt"])
    assert rp.check(tmp_path, ("0", "1"))[0] == []
    (tmp_path / "in.txt").write_text("3\n1\n2\n4\n")
    assert rp.check(tmp_path)[0] == ["input in.txt differs from the manifest"]


def test_workbench_outputs():
    a = (H / "expected" / "wb3_16_a.txt").read_text()
    b = (H / "expected" / "wb3_16_b.txt").read_text()
    assert a.count("NOT detected") == 1 and a.count(" detected ") - a.count("NOT detected ") == 7
    assert "clean runs: 6, problems: 0" in b and "runs that differ from the manifest: 5" in b
