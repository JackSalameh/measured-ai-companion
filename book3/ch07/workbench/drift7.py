"""Chapter 7 (Volume III), part B tools: the IMS indicators, a one-sided CUSUM, its false-alarm calibration
by a moving-block bootstrap, a sliding two-sample Kolmogorov-Smirnov test, and split conformal intervals for
the forecasts of chapter 6."""
import csv
import math
import pathlib
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
sys.path.insert(0, str(SP.volume(3) / "ch06" / "workbench"))
DATA = next(p for p in HERE.parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

REF_FIT = (0, 150)      # records used to estimate the in-control mean and SD
REF_CHECK = (150, 300)  # healthy records kept aside to count false alarms
MONITOR = 300           # monitoring starts here (50 hours into the test)


def ims():
    """Indicators of the second IMS test, the last two records (rig stopped) dropped: 982 records."""
    rows = list(csv.DictReader(open(HERE / "data_ims" / "ims2_b1_indicators.csv", encoding="utf-8")))[:-2]
    cols = {k: np.array([float(r[k]) for r in rows]) for k in ("rms_b1", "rms_b2", "rms_b3", "rms_b4", "kurt_b1")}
    return cols, [r["file"] for r in rows]


def standardize(x, ref=REF_FIT):
    a, b = ref
    return (x - x[a:b].mean()) / x[a:b].std(ddof=1)


def cusum_alarms(z, k, h, start, stop=None):
    """One-sided upper CUSUM (Page 1954; NIST e-Handbook 6.3.2.3): S_t = max(0, S_{t-1} + z_t - k), alarm when
    S_t > h, then restart at 0. Returns the alarm records in [start, stop)."""
    s, out = 0.0, []
    for t in range(start, len(z) if stop is None else stop):
        s = max(0.0, s + z[t] - k)
        if s > h:
            out.append(t)
            s = 0.0
    return out


def block_bootstrap_arl(z_ref, k, hs, block=12, n_sims=2000, cap=20000, seed=7201):
    """In-control average run length of the CUSUM for each decision interval in hs, estimated on series built
    by the moving-block bootstrap (Kunsch 1989) of the reference values: blocks of `block` consecutive values,
    drawn with replacement and joined. Runs that reach `cap` without an alarm count as cap (so the estimate is
    a lower bound when the cap is reached). Returns {h: (ARL estimate, share of runs reaching the cap)}."""
    g = Rng(seed)
    m = len(z_ref) - block + 1
    hs = np.asarray(hs, float)
    S = np.zeros((n_sims, len(hs)))
    first = np.full((n_sims, len(hs)), cap)
    alive = np.ones((n_sims, len(hs)), bool)
    starts = np.zeros(n_sims, int)
    for t in range(cap):
        j = t % block
        if j == 0:
            starts = np.array([g.index(m) for _ in range(n_sims)])
        zt = z_ref[starts + j][:, None]
        S = np.maximum(0.0, S + zt - k)
        hit = alive & (S > hs[None, :])
        first[hit] = t + 1
        alive &= ~hit
        if not alive.any():
            break
    return {float(h): (float(first[:, i].mean()), float(np.mean(first[:, i] == cap))) for i, h in enumerate(hs)}


def iid_arl(k, hs, n_sims=2000, cap=20000, seed=7202):
    """The same CUSUM on independent standard normal values (the textbook assumption)."""
    g = Rng(seed)
    hs = np.asarray(hs, float)
    S = np.zeros((n_sims, len(hs)))
    first = np.full((n_sims, len(hs)), cap)
    alive = np.ones((n_sims, len(hs)), bool)
    for t in range(cap):
        zt = np.array([g.normal(0.0, 1.0) for _ in range(n_sims)])[:, None]
        S = np.maximum(0.0, S + zt - k)
        hit = alive & (S > hs[None, :])
        first[hit] = t + 1
        alive &= ~hit
        if not alive.any():
            break
    return {float(h): (float(first[:, i].mean()), float(np.mean(first[:, i] == cap))) for i, h in enumerate(hs)}


def ks_windows(x, ref, w, start, step):
    """Two-sample Kolmogorov-Smirnov p-values of each window x[t:t+w] against the reference values
    (SciPy's default, the exact distribution for samples this small)."""
    return [(t, float(stats.ks_2samp(ref, x[t:t + w]).pvalue)) for t in range(start, len(x) - w + 1, step)]


def ks_stat(ref, win):
    return float(stats.ks_2samp(ref, win).statistic)


def ks_p_stephens(d, n1, n2, terms=100):
    """Asymptotic two-sample p-value with Stephens' small-sample correction,
    lambda = (sqrt(ne) + 0.12 + 0.11/sqrt(ne)) d, ne = n1 n2 / (n1 + n2); the formula MATLAB's kstest2 uses."""
    ne = n1 * n2 / (n1 + n2)
    lam = max((math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d, 0.0)
    j = np.arange(1, terms + 1)
    return float(min(1.0, max(0.0, 2 * np.sum((-1.0) ** (j - 1) * np.exp(-2 * lam ** 2 * j ** 2)))))


def lag1(z):
    return float(np.corrcoef(z[:-1], z[1:])[0, 1])


def conformal_radius(abs_errors, alpha):
    """Split conformal for regression (Lei et al. 2018): the ceil((n+1)(1-alpha))-th smallest absolute error;
    infinite when that rank exceeds n."""
    e = np.sort(np.asarray(abs_errors))
    n = len(e)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(e[k - 1])
