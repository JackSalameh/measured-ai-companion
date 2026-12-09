"""Answers to the chapter 2 lab and problems that need a computation.

Lab (b): the R004 band RMS with SciPy's default end padding and with none (padlen = 0), on the whole record
and on the interior (samples 600 to 11,399).
Problem 3: the IIR filters of example 3 against the analog Butterworth formula, with and without the
bilinear transform's frequency warping.
Stretch: features of all 120 records (written to out/features_python.txt for the MATLAB comparison).
"""
import pathlib
import sys

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sig  # noqa: E402
import wb2_2_b_pipeline as P  # noqa: E402


def lab_b():
    v, _ = sig.record(3)
    print("Lab (b). R004 band RMS, zero-phase band-pass, two end treatments")
    for label, kw in (("default padding", {}), ("no padding (padlen=0)", {"padlen": 0})):
        y = ss.sosfiltfilt(P.SOS, v, **kw)
        print(f"  {label:24s} whole record {np.sqrt(np.mean(y ** 2)):.6f}  interior {np.sqrt(np.mean(y[600:-600] ** 2)):.6f}")


def gust_vs_matlab():
    """SciPy's filtfilt with method='gust' against MATLAB's filtfilt (expected/matlab_g5.txt), whole-record band RMS."""
    here = pathlib.Path(__file__).parent
    m = {l.split()[0]: float(l.split()[1]) for l in (here / "expected" / "matlab_g5.txt").read_text().splitlines() if l and not l.startswith("#")}
    b, a = ss.sos2tf(P.SOS)
    print("\nSciPy end treatments against MATLAB filtfilt, whole-record band RMS, relative difference")
    for k, name in ((0, "R001"), (3, "R004")):
        v, _ = sig.record(k)
        ref = m[f"r{k}_bandrms"]
        d = abs(np.sqrt(np.mean(ss.sosfiltfilt(P.SOS, v) ** 2)) - ref) / ref
        g = abs(np.sqrt(np.mean(ss.filtfilt(b, a, v, method="gust") ** 2)) - ref) / ref
        print(f"  {name}: default {d:.1e}, method='gust' {g:.1e}")


def problem3(fs=2000, fc=150, n=4):
    print("\nProblem 3. Butterworth order 4, cutoff 150 Hz, fs = 2000 Hz: gain of the blocked tone")
    warp = lambda f: np.tan(np.pi * f / fs)  # noqa: E731
    for kind, f in (("low-pass at 400 Hz", 400.0), ("high-pass at 50 Hz", 50.0)):
        r = f / fc if kind.startswith("low") else fc / f
        rw = warp(f) / warp(fc) if kind.startswith("low") else warp(fc) / warp(f)
        sos = ss.butter(n, fc, "lowpass" if kind.startswith("low") else "highpass", fs=fs, output="sos")
        _, h = ss.sosfreqz(sos, worN=[f], fs=fs)
        print(f"  {kind:20s} analog formula {1 / np.sqrt(1 + r ** (2 * n)):.4f}  with warping {1 / np.sqrt(1 + rw ** (2 * n)):.4f}  digital filter {abs(h[0]):.4f}")


def stretch():
    out = pathlib.Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    with open(out / "features_python.txt", "w") as fh:
        for k in range(120):
            v, c = sig.record(k)
            f = P.features(v, c)
            fh.write(f"{k} {f['band_frac']:.15g} {f['centroid']:.15g} {f['side_db']:.15g}\n")
    print("\nStretch. Features of 120 records written to out/features_python.txt")


if __name__ == "__main__":
    lab_b()
    gust_vs_matlab()
    problem3()
    stretch()
