"""Tests for the chapter 3 Workbench (Volume II). They need the CWRU files (get_cwru.py)."""
import hashlib
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import cwru
import wb2_3_a_envelope as wa
import wb2_3_b_split_audit as wb

HERE = pathlib.Path(__file__).parent


def _have_data():
    try:
        cwru.folder()
        return True
    except FileNotFoundError:
        return False


# Checks that read the CWRU files are skipped, not failed, when the data has not been downloaded.
needs_data = pytest.mark.skipif(not _have_data(), reason="needs the CWRU bearing data: run get_cwru.py and set MEASUREDAI_CWRU")


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@needs_data
def test_files_match_manifest():
    for line in (HERE / "cwru_manifest.txt").read_text().splitlines():
        name, size, sha = line.split()
        p = cwru.folder() / f"{name}.mat"
        assert p.stat().st_size == int(size)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha


@pytest.mark.parametrize("name", [pytest.param("wb2_3_a_envelope", marks=needs_data),
                                  pytest.param("wb2_3_b_split_audit", marks=needs_data), "ex3_mcsa",
                                  pytest.param("ex3_lab_answers", marks=needs_data)])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_defect_formulas_reproduce_listed_multiples():
    f = wa.part1()
    assert abs(f["bpfo"] - cwru.MULT["OR"]) < 1e-4 and abs(f["bpfi"] - cwru.MULT["IR"]) < 1e-4
    assert abs(f["ftf"] - cwru.MULT["FTF"]) < 1e-4 and abs(2 * f["bsf"] - cwru.MULT["B"]) < 2e-4


@needs_data
def test_normal_records_are_48k():
    """At 48 kHz the largest low-frequency line of record 100 is twice its shaft speed (1,725 rpm)."""
    import scipy.io as sio
    x = sio.loadmat(cwru.folder() / "100.mat")["X100_DE_time"].ravel()
    a = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / 48000)
    s = (f > 5) & (f < 100)
    assert abs(f[s][np.argmax(a[s])] - 2 * 1725 / 60) < 0.2


@needs_data
def test_record_99_reads_its_own_variable():
    import scipy.io as sio
    m = sio.loadmat(cwru.folder() / "99.mat")
    x, _ = cwru.load(99)
    assert "X098_DE_time" in m and len(x) == math.ceil(len(m["X099_DE_time"].ravel()) / 4)


def test_wilson_matches_formula_case():
    lo, hi = wb.wilson(18, 44)
    assert abs(lo - 0.2770) < 5e-4 and abs(hi - 0.5559) < 5e-4


def test_matlab_agrees():
    """G5: MATLAB R2025b (wb2_3_check.m) on the same files: same kurtosis band and same envelope peak for
    all 44 fault records; segment features within 1e-3 relative (filter ends and the 48 kHz reduction)."""
    P, M = {}, {}
    for fn, d in (("g5_python.txt", P), ("matlab_ch3.txt", M)):
        for line in (HERE / "expected" / fn).read_text().splitlines():
            t = line.split()
            if t and t[0] == "peak":
                d[("peak", t[1])] = (t[2], float(t[3]))
            elif t and t[0] == "feat":
                d[(t[1], t[2])] = np.array([float(v) for v in t[3:]])
    for k, v in P.items():
        if k[0] == "peak":
            assert M[k][0] == v[0] and abs(M[k][1] - v[1]) < 1e-5
        else:
            assert np.all(np.abs(M[k] - v) <= 1e-3 * np.abs(v))
