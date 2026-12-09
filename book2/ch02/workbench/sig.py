"""Shared helpers for chapter 2 (Volume II): the P2 motor records and a few spectral tools in NumPy.

The records come from the series generator (workbench/data/gen_signals.py, frozen v1.0): one second at
12,000 samples per second; shaft at 25 Hz and its second harmonic; faulty records add decaying bursts at a
3,000 Hz resonance, 87.5 times per second, and current sidebands at 25 Hz and 75 Hz around the 50 Hz supply.
"""
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
import gen_signals  # noqa: E402

FS = gen_signals.FS
G = gen_signals.G


def record(k):
    """Vibration (m/s^2) and current (A) of record k; record k is faulty when k % 4 == 3, as in the series file."""
    vib, cur = gen_signals.record(k, k % 4 == 3)
    return np.array(vib), np.array(cur)


def hann(n, periodic=True):
    """Hann window. periodic=True: the DFT-even form for spectral analysis (MATLAB hann(n,'periodic'),
    SciPy get_window('hann', n)); periodic=False: the symmetric form (MATLAB hann(n), SciPy windows.hann(n))."""
    m = n if periodic else n - 1
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / m)


def amplitude_spectrum(x, w):
    """One-sided amplitude spectrum of x under window w, corrected by the window's coherent gain sum(w),
    so that a sinusoid of amplitude A on a bin reads A. Returns (frequencies in bins, amplitudes)."""
    n = len(x)
    X = np.fft.rfft(x * w)
    a = 2 * np.abs(X) / np.sum(w)
    a[0] /= 2
    if n % 2 == 0:
        a[-1] /= 2
    return np.arange(len(a)), a


def averaged_psd(x, fs, nseg=1024, window=None):
    """Averaged periodogram (Welch's method without detrending): segments of nseg samples, 50% overlap,
    periodic Hann window by default; one-sided power spectral density in units^2/Hz."""
    w = hann(nseg) if window is None else window
    hop = nseg // 2
    starts = range(0, len(x) - nseg + 1, hop)
    p = np.zeros(nseg // 2 + 1)
    for s in starts:
        X = np.fft.rfft(x[s:s + nseg] * w)
        p += np.abs(X) ** 2
    p /= len(starts) * fs * np.sum(w ** 2)
    p[1:-1] *= 2                       # one-sided: double all but DC and Nyquist
    return np.arange(len(p)) * fs / nseg, p
