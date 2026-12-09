"""Tests for the chapter 2 Workbench (Volume II)."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import scipy.signal as ss

import sig
import wb2_2_a_window_explorer as wa
import ex2_dft as ex

HERE = pathlib.Path(__file__).parent
EDGE_KEYS = {"r0_bandrms", "r3_bandrms", "r0_dec_power", "r3_dec_power"}   # include the record ends


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["ex2_dft", "wb2_2_a_window_explorer", "wb2_2_b_pipeline", "g5_reference", "ex2_lab_answers"])
def test_outputs_match_expected(name):
    assert run(name + ".py") == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8")


def test_hand_dft_matches_fft():
    x = np.random.default_rng(2).standard_normal(16)
    assert np.allclose(ex.dft(x), np.fft.fft(x), atol=1e-12)


def test_windows_match_scipy_both_forms():
    for name, sp in (("Hann", "hann"), ("Hamming", "hamming"), ("Blackman", "blackman"), ("flat top", "flattop")):
        a = wa.WINDOWS[name]
        assert np.allclose(wa.cosine_window(a, 1024), ss.get_window(sp, 1024), atol=1e-14)            # periodic
        assert np.allclose(wa.cosine_window(a, 1024, False), getattr(ss.windows, sp)(1024), atol=1e-14)  # symmetric


def test_averaged_psd_equals_scipy_welch():
    v, _ = sig.record(3)
    f, p = sig.averaged_psd(v, sig.FS, nseg=1024)
    f2, p2 = ss.welch(v, sig.FS, window="hann", nperseg=1024, noverlap=512, detrend=False, scaling="density")
    assert np.allclose(f, f2) and np.allclose(p, p2, rtol=1e-12)


def test_amplitude_spectrum_reads_tone_amplitude():
    n = 1000
    x = 3.0 * np.sin(2 * np.pi * 50 * np.arange(n) / n)
    _, a = sig.amplitude_spectrum(x, sig.hann(n))
    assert abs(a[50] - 3.0) < 1e-12


def test_aliased_frequency():
    fs = 2400
    t = np.arange(fs) / fs
    a = np.abs(np.fft.rfft(np.sin(2 * np.pi * 3000 * t)))
    assert np.argmax(a) == 600                     # 3,000 Hz sampled at 2,400 Hz reads as 600 Hz


def test_matlab_agrees_with_python():
    """G5: MATLAB R2025b (wb2_2_b_pipeline.m) against Python on the same regenerated records.
    Records, Welch features, sidebands and interior filtering agree to 1e-9 relative; values that
    include the first and last few hundred samples agree to 1e-2, because filtfilt and decimate treat
    the record ends differently in the two libraries."""
    read = lambda f: {l.split()[0]: float(l.split()[1]) for l in (HERE / "expected" / f).read_text().splitlines() if l and not l.startswith("#")}  # noqa: E731
    m, p = read("matlab_g5.txt"), read("g5_reference.txt")
    for k, v in p.items():
        tol = 1e-2 if k in EDGE_KEYS else 1e-9
        assert abs(m[k] - v) <= tol * abs(v), k


def test_matlab_features_all_records():
    """Stretch exercise, done for G5: MATLAB features of all 120 records equal Python's to 1e-9 relative."""
    subprocess.run([sys.executable, str(HERE / "ex2_lab_answers.py")], capture_output=True, check=True, cwd=HERE)
    m = np.loadtxt(HERE / "expected" / "matlab_all120.txt")
    p = np.loadtxt(HERE / "out" / "features_python.txt")
    assert (m[:, 0] == p[:, 0]).all()
    assert np.all(np.abs(m[:, 1:] - p[:, 1:]) <= 1e-9 * np.abs(p[:, 1:]))


def test_matlab_decimate_keeps_other_samples():
    """MATLAB's decimate(v,5) on R004 equals SciPy's zero-phase Chebyshev filter sampled at indices 4, 9, 14, ...
    (MATLAB's samples 5, 10, 15, ...) in the interior; SciPy's decimate keeps indices 0, 5, 10, ..."""
    n, ss_all, ss_mid, d1201, d2 = np.loadtxt(HERE / "expected" / "matlab_decimate.txt")
    v, _ = sig.record(3)
    b, a = ss.cheby1(8, 0.05, 0.8 / 5)
    y = ss.filtfilt(b, a, v)
    assert np.allclose(ss.decimate(v, 5), y[0::5])                      # SciPy: first sample of each group
    m = y[4::5]                                                          # MATLAB: last sample of each group
    assert len(m) == n and abs(m[1200] - d1201) < 1e-9 and abs(np.sum(m[200:-200] ** 2) - ss_mid) < 1e-6 * ss_mid
    assert abs(y[0::5][1200] - d1201) > 1e-2                             # without the shift they disagree
