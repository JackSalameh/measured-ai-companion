"""The CWRU bearing records used in chapters 3 to 5 of Volume II: catalogue, loading, segments, features.

Data: Case Western Reserve University Bearing Data Center, 12 kHz drive-end files (fault diameters
0.007, 0.014, 0.021 and 0.028 inch; inner race, ball, outer race at 6:00; motor loads 0 to 3 hp) and the
four normal-baseline files. The files are not redistributed: get_cwru.py (or get_cwru.m) downloads them
from the Center's server, and cwru_manifest.txt holds the size and SHA-256 of each file as downloaded on
2 December 2026. Set the folder with the environment variable MEASUREDAI_CWRU.

Quirks handled here, found while loading the files (chapter 3, "The data"):
  * the normal-baseline records were sampled at 48,000 samples per second; they are reduced to 12,000 with
    scipy.signal.decimate (order-8 Chebyshev, zero-phase), as chapter 2 taught;
  * 99.mat also contains the variables of record 98; the loader reads the variable named after the file;
  * the 0.028-inch files (3001 to 3008) carry other internal names (X056 to X059, X048 to X051) and no
    speed; their speed is taken from the table of the Data Center (1797, 1772, 1750, 1730 rpm);
  * 98.mat and 99.mat carry no speed either; the table's 1772 and 1750 rpm are used.
"""
import os
import pathlib
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as ss

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ch01" / "workbench"))
import mlkit  # noqa: E402,F401  (re-exported: the Volume II toolkit)

FS = 12000
SEG = 2048
TABLE_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
# Bearing 6205-2RS JEM SKF at the drive end, defect frequencies as multiples of the shaft speed,
# as listed by the Data Center ("Bearing information"). The rolling-element value is twice the ball
# spin frequency (chapter 3, "Where the frequencies come from").
MULT = {"IR": 5.4152, "OR": 3.5848, "B": 4.7135, "FTF": 0.39828}
GEOM = {"d": 0.3126, "D": 1.537}             # ball and pitch diameters, inches


def _catalogue():
    rows = []                                # (file, location, diameter in mils, load in hp)
    blocks = {("IR", 7): 105, ("IR", 14): 169, ("IR", 21): 209, ("IR", 28): 3001,
              ("B", 7): 118, ("B", 14): 185, ("B", 21): 222, ("B", 28): 3005,
              ("OR", 7): 130, ("OR", 14): 197, ("OR", 21): 234}
    for (loc, dia), first in blocks.items():
        for load in range(4):
            rows.append((first + load, loc, dia, load))
    for load in range(4):
        rows.append((97 + load, "N", 0, load))
    return rows


CATALOGUE = _catalogue()
INFO = {r[0]: r for r in CATALOGUE}


def folder():
    env = os.environ.get("MEASUREDAI_CWRU")
    for p in ([env] if env else []) + ["/mnt/user-data/uploads/Book2/data/cwru", str(HERE / "cwru_data")]:
        if p and pathlib.Path(p, "105.mat").exists():
            return pathlib.Path(p)
    raise FileNotFoundError("CWRU files not found: run get_cwru.py and set MEASUREDAI_CWRU")


def load(f):
    """Drive-end acceleration of file f at 12,000 samples per second, and the shaft speed in Hz."""
    m = sio.loadmat(folder() / f"{f}.mat")
    keys = [k for k in m if k.endswith("_DE_time")]
    own = [k for k in keys if k.startswith(f"X{f:03d}_")]
    x = m[(own or keys)[0]].ravel().astype(float)
    rpm_key = [k for k in m if k.endswith("RPM")]
    rpm = float(np.ravel(m[rpm_key[0]])[0]) if rpm_key else float(TABLE_RPM[INFO[f][3]])
    if INFO[f][1] == "N":
        x = ss.decimate(x, 4)               # 48 kHz -> 12 kHz
    return x, rpm / 60.0


def segments(x, n=SEG):
    k = len(x) // n
    return x[: k * n].reshape(k, n)


BANDS = [(lo, lo + 1000) for lo in range(0, 6000, 1000)]
ENV_BANDS = [(500, 1500), (1500, 2500), (2500, 3500), (3500, 4500), (4500, 5500)]
FEATURES = ["rms", "kurtosis", "crest", "skewness", "env_IR", "env_OR", "env_B"] + [f"band_{lo // 1000}_{hi // 1000}k" for lo, hi in BANDS]
_SOS = {b: ss.butter(4, b, btype="bandpass", fs=FS, output="sos") for b in ENV_BANDS}


def kurt(y):
    y = y - y.mean()
    return float(np.mean(y ** 4) / np.mean(y ** 2) ** 2)


def best_band(x):
    """The candidate band whose band-passed signal has the largest kurtosis: impacts make a band peaky.
    Uses no labels, so it can be chosen on any record, including test records."""
    ks = [kurt(ss.sosfiltfilt(_SOS[b], x)) for b in ENV_BANDS]
    return ENV_BANDS[int(np.argmax(ks))]


def envelope_spectrum(x, band=None, fs=FS):
    """Band-pass (Butterworth, order 4 per edge, zero-phase; band chosen by best_band when not given),
    envelope by the Hilbert transform, mean removed, Hann window, amplitude spectrum.
    Returns (frequencies, amplitudes, band)."""
    band = band or best_band(x)
    sos = _SOS[band] if fs == FS and band in _SOS else ss.butter(4, band, btype="bandpass", fs=fs, output="sos")
    e = np.abs(ss.hilbert(ss.sosfiltfilt(sos, x)))
    e = e - e.mean()
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(len(e)) / len(e))
    return np.fft.rfftfreq(len(e), 1 / fs), 2 * np.abs(np.fft.rfft(e * w)) / w.sum(), band


def features(seg, fr):
    """Thirteen condition indicators of one segment; fr is the shaft speed in Hz."""
    x = seg - seg.mean()
    rms = np.sqrt(np.mean(x ** 2))
    out = [rms, np.mean(x ** 4) / rms ** 4, np.max(np.abs(x)) / rms, np.mean(x ** 3) / rms ** 3]
    f, a, _ = envelope_spectrum(seg)
    ref = np.median(a[(f > 10) & (f < 500)])
    for key in ("IR", "OR", "B"):
        k = int(round(MULT[key] * fr * len(seg) / FS))      # nearest bin; the largest of it and its neighbours
        out.append(a[k - 1:k + 2].max() / ref)
    X = np.abs(np.fft.rfft(x * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(len(x)) / len(x))))) ** 2
    fq = np.fft.rfftfreq(len(x), 1 / FS)
    tot = X.sum()
    out += [X[(fq >= lo) & (fq < hi)].sum() / tot for lo, hi in BANDS]
    return np.array(out)


def table(files=None, n_max=None):
    """Feature table: X (segments x 13), and per segment the file, location, diameter and load."""
    files = files or [r[0] for r in CATALOGUE]
    X, meta = [], []
    for f in files:
        x, fr = load(f)
        S = segments(x)[:n_max]
        for s in S:
            X.append(features(s, fr))
            meta.append(INFO[f])
    meta = np.array(meta, dtype=object)
    return np.array(X), meta
