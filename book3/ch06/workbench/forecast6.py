"""Forecasting toolkit for chapter 6 (Volume III): seeded series, five classical forecasters, a rolling-origin
protocol and one scorer (WB3.6-b) used for every forecaster, including any external model's prediction file.

Everything here is deterministic. Quantiles use the Hyndman-Fan type 7 rule (NumPy's default), written out
so that the MATLAB cross-check can repeat it exactly."""
import csv
import math
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

HERE = pathlib.Path(__file__).parent
M = 24                 # season length of the synthetic series (hourly data, daily cycle)
LENGTH = 720           # 30 days of hourly values
H = 24                 # forecast horizon: one day
N_CAL, N_TEST = 10, 10 # rolling origins: 10 for interval calibration, 10 scored
STEP = 24
ORIGINS = [LENGTH - STEP * (N_CAL + N_TEST - k) for k in range(N_CAL + N_TEST)]  # 240, 264, ..., 696


# ---------------------------------------------------------------- data
def make_series(seed=6101):
    """12 series, 4 per family: S seasonal with AR(1) noise, T the same plus a linear trend, W a random walk."""
    r = Rng(seed)
    out = {}
    for fam in "STW":
        for j in range(4):
            if fam == "W":
                sd = r.uniform(0.5, 1.5)
                y, v = [], 100.0
                for _ in range(LENGTH):
                    v += r.normal(0.0, sd)
                    y.append(v)
            else:
                a, ph, sd = r.uniform(5, 15), r.uniform(0, 2 * math.pi), r.uniform(1, 3)
                b = r.uniform(0.02, 0.05) if fam == "T" else 0.0
                e, y = 0.0, []
                for t in range(LENGTH):
                    e = 0.6 * e + r.normal(0.0, sd)
                    y.append(50.0 + b * t + a * math.sin(2 * math.pi * t / M + ph) + e)
            out[f"{fam}{j + 1}"] = np.array(y)
    return out


def ims_series():
    """Bearing 1 RMS from the IMS second test (NASA PCoE), one value per 10-minute record. The last two records
    (06:12:39 and 06:22:39 on 19 February), with RMS near 0.002 against 0.46 just before, were taken after the
    rig stopped and are dropped: 982 values remain."""
    rows = list(csv.DictReader(open(HERE / "data_ims" / "ims2_b1_indicators.csv", encoding="utf-8")))
    y = np.array([float(r["rms_b1"]) for r in rows])
    return y[:-2], [r["file"] for r in rows][:-2]


# ---------------------------------------------------------------- quantiles (type 7)
def q7(x, p):
    x = np.sort(np.asarray(x, float))
    h = (len(x) - 1) * p
    lo = math.floor(h)
    return x[lo] + (h - lo) * (x[min(lo + 1, len(x) - 1)] - x[lo])


# ---------------------------------------------------------------- forecasters (each sees y[:o] only)
def f_naive(y, h, m):
    return np.full(h, y[-1])


def f_snaive(y, h, m):
    return np.array([y[len(y) - m + (i % m)] for i in range(h)])


GRID_A = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
GRID_B = (0.0, 0.01, 0.05, 0.1)
GRID_G = (0.05, 0.1, 0.2, 0.3, 0.5)   # gamma* (see hw_fit)


def hw_fit(y, m, horizon=1):
    """Additive Holt-Winters. Level and trend follow Hyndman and Athanasopoulos (FPP3, sec. 8.3); the seasonal
    update is written s_t = g*(y_t - l_t) + (1 - g*) s_{t-m}, which FPP3 shows equals its component form with
    gamma = g*(1 - alpha), so g* in (0, 1] keeps the usual restriction 0 <= gamma <= 1 - alpha. GRID_G holds g*.
    Start: level = mean of season 1, trend = (mean season 2 - mean season 1)/m, seasonals = season-1 values
    minus that level. All 160 (alpha, beta, g*) on the grid are run at once. horizon = 1 keeps the triple with
    the least in-sample one-step squared error (from t = m on), the usual criterion; horizon = H keeps the triple
    with the least mean squared error of the in-sample 1..H-step forecasts made from every t >= 2m (first in
    grid order on ties). Returns the final state of that triple and the triple."""
    A, B, G = (g.ravel() for g in np.meshgrid(GRID_A, GRID_B, GRID_G, indexing="ij"))
    lv = np.full(A.size, y[:m].mean())
    tr = np.full(A.size, (y[m:2 * m].mean() - y[:m].mean()) / m)
    s = np.tile(y[:m] - y[:m].mean(), (A.size, 1))
    sse = np.zeros(A.size)
    steps = np.arange(1, horizon + 1)
    for t in range(m, len(y)):
        k = t % m
        f = lv + tr + s[:, k]
        if horizon == 1:
            sse += (y[t] - f) ** 2
        nl = A * (y[t] - s[:, k]) + (1 - A) * (lv + tr)
        tr = B * (nl - lv) + (1 - B) * tr
        s[:, k] = G * (y[t] - nl) + (1 - G) * s[:, k]
        lv = nl
        if horizon > 1 and t >= 2 * m - 1 and t + horizon < len(y):
            fh = lv[:, None] + steps[None, :] * tr[:, None] + s[:, (t + steps) % m]
            sse += ((y[t + steps][None, :] - fh) ** 2).sum(axis=1)
    i = int(np.argmin(sse))
    return (lv[i], tr[i], s[i].copy(), len(y)), (A[i], B[i], G[i])


def f_hw(y, h, m, params_from=None, horizon=1):
    """params_from: a longer series to choose (alpha, beta, gamma) on (kept for experiments with leaks)."""
    if params_from is None:
        (lv, tr, s, n), _ = hw_fit(y, m, horizon)
    else:
        _, (a, b, g) = hw_fit(params_from, m)
        lv, tr, s = y[:m].mean(), (y[m:2 * m].mean() - y[:m].mean()) / m, y[:m] - y[:m].mean()
        for t in range(m, len(y)):
            k = t % m
            nl = a * (y[t] - s[k]) + (1 - a) * (lv + tr)
            tr = b * (nl - lv) + (1 - b) * tr
            s[k] = g * (y[t] - nl) + (1 - g) * s[k]
            lv = nl
        n = len(y)
    return np.array([lv + (i + 1) * tr + s[(n + i) % m] for i in range(h)])


def _lagmat(y, p):
    X = np.column_stack([y[p - j - 1:len(y) - j - 1] for j in range(p)])  # column j = lag j+1
    return X, y[p:]


def f_ar(y, h, p):
    """Linear autoregression on lags 1..p with an intercept, least squares, forecast recursively."""
    X, t = _lagmat(y, p)
    w = np.linalg.lstsq(np.column_stack([np.ones(len(t)), X]), t, rcond=None)[0]
    hist = list(y)
    for _ in range(h):
        hist.append(w[0] + sum(w[j + 1] * hist[-1 - j] for j in range(p)))
    return np.array(hist[len(y):])


def stumps_fit(X, t, rounds=100, lr=0.1):
    """Gradient boosting with squared loss and depth-1 trees (stumps). A split is placed halfway between two
    distinct sorted values; the best split minimizes the squared error of the residuals (first feature, then
    lowest threshold, on ties)."""
    f0 = t.mean()
    r = t - f0
    n = len(t)
    order = [np.argsort(X[:, j], kind="stable") for j in range(X.shape[1])]
    trees = []
    for _ in range(rounds):
        best = None
        for j in range(X.shape[1]):
            xs, rs = X[order[j], j], r[order[j]]
            cs = np.cumsum(rs)
            tot = cs[-1]
            k = np.arange(1, n)
            ok = xs[1:] > xs[:-1]
            if not ok.any():
                continue
            gain = cs[:-1] ** 2 / k + (tot - cs[:-1]) ** 2 / (n - k)
            gain = np.where(ok, gain, -np.inf)
            i = int(np.argmax(gain))
            if best is None or gain[i] > best[0] + 1e-12:
                best = (gain[i], j, (xs[i] + xs[i + 1]) / 2, cs[i] / (i + 1), (tot - cs[i]) / (n - i - 1))
        _, j, thr, vl, vr = best
        upd = np.where(X[:, j] <= thr, vl, vr)
        r = r - lr * upd
        trees.append((j, thr, lr * vl, lr * vr))
    return f0, trees


def stumps_predict(model, x):
    f0, trees = model
    return f0 + sum(vl if x[j] <= thr else vr for j, thr, vl, vr in trees)


def f_gbm(y, h, p, phase=None):
    """Boosted stumps on lags 1..p (plus the position in the season when phase is given), recursive."""
    X, t = _lagmat(y, p)
    if phase:
        X = np.column_stack([X, np.arange(p, len(y)) % phase])
    model = stumps_fit(X, t)
    hist = list(y)
    for i in range(h):
        x = [hist[-1 - j] for j in range(p)] + ([(len(y) + i) % phase] if phase else [])
        hist.append(stumps_predict(model, x))
    return np.array(hist[len(y):])


SYN_METHODS = {
    "naive": lambda y, h: f_naive(y, h, M),
    "snaive": lambda y, h: f_snaive(y, h, M),
    "hw": lambda y, h: f_hw(y, h, M),
    "hw_h24": lambda y, h: f_hw(y, h, M, horizon=H),
    "ar24": lambda y, h: f_ar(y, h, 24),
    "gbm24": lambda y, h: f_gbm(y, h, 24, phase=M),
}


# ---------------------------------------------------------------- protocol and scorer (WB3.6-b)
def rolling(series, methods, origins, h):
    """Point forecasts for every series, origin and method; each forecaster sees y[:o] only."""
    rows = []
    for name, y in series.items():
        for o in origins:
            for meth, f in methods.items():
                p = f(y[:o], h)
                rows += [dict(series=name, origin=o, h=i + 1, method=meth, point=float(p[i])) for i in range(h)]
    return rows


def add_intervals(rows, series, n_cal, lo=0.1, hi=0.9):
    """Empirical intervals: for the k-th origin, the type-7 quantiles of the errors y - point at the same
    horizon from all earlier origins of the same series and method (at least n_cal of them). Rows of the
    first n_cal origins get no interval and are not scored."""
    idx = {}
    for r in rows:
        idx.setdefault((r["series"], r["method"], r["h"]), []).append(r)
    for (s, meth, h), rs in idx.items():
        rs.sort(key=lambda r: r["origin"])
        errs = []
        for k, r in enumerate(rs):
            y = series[s][r["origin"] + h - 1]
            if k >= n_cal:
                r["lo"], r["hi"] = r["point"] + q7(errs, lo), r["point"] + q7(errs, hi)
            errs.append(y - r["point"])
    return rows


REQUIRED = ("series", "origin", "h", "method", "point", "lo", "hi")


def check_protocol(rows, series, origins, h):
    """The fairness checks of WB3.6-b. Returns a list of problems (empty if the file follows the protocol)."""
    probs = []
    seen = {}
    for r in rows:
        if any(k not in r for k in REQUIRED):
            probs.append(f"missing column in row {r}")
            break
        key = (r["series"], int(r["origin"]), int(r["h"]), r["method"])
        seen[key] = seen.get(key, 0) + 1
        if r["series"] not in series:
            probs.append(f"unknown series {r['series']}")
        if int(r["origin"]) not in origins:
            probs.append(f"origin {r['origin']} not in the protocol")
        if not (1 <= int(r["h"]) <= h):
            probs.append(f"horizon {r['h']} outside 1..{h}")
        if not float(r["lo"]) <= float(r["hi"]):
            probs.append(f"lower bound above upper bound at {key}")
    for meth in {k[3] for k in seen}:
        for s in series:
            for o in origins:
                for i in range(1, h + 1):
                    c = seen.get((s, o, i, meth), 0)
                    if c != 1:
                        probs.append(f"{meth}: {s} origin {o} h {i} appears {c} times")
    return sorted(set(probs))


def score(rows, series, m):
    """Per method: mean MASE over all (series, origin) pairs, the geometric mean over series of the MASE
    relative to the method called 'snaive' (or 'naive' when m = 1), interval coverage and mean scaled width.
    Scale of a (series, origin): mean |y_t - y_{t-m}| over t = m .. origin-1 (in-sample, m-step naive)."""
    base = "snaive" if m > 1 else "naive"
    acc = {}
    for r in rows:
        if "lo" not in r:
            continue
        y = series[r["series"]]
        o = int(r["origin"])
        key = (r["method"], r["series"], o)
        a = acc.setdefault(key, {"ae": [], "cov": [], "w": []})
        yt = y[o + int(r["h"]) - 1]
        a["ae"].append(abs(yt - float(r["point"])))
        a["cov"].append(float(r["lo"]) <= yt <= float(r["hi"]))
        a["w"].append(float(r["hi"]) - float(r["lo"]))
        a["scale"] = float(np.mean(np.abs(y[m:o] - y[:o - m])))
        if a["scale"] == 0.0:
            raise ValueError(f"MASE undefined for {r['series']} at origin {o}: in-sample naive errors are all zero")
    out = {}
    methods = sorted({k[0] for k in acc})
    for meth in methods:
        ks = [k for k in acc if k[0] == meth]
        mase = {k: np.mean(acc[k]["ae"]) / acc[k]["scale"] for k in ks}
        per_series = {}
        for k, v in mase.items():
            per_series.setdefault(k[1], []).append(v)
        out[meth] = dict(
            mase=float(np.mean(list(mase.values()))),
            per_series={s: float(np.mean(v)) for s, v in per_series.items()},
            cov=float(np.mean([c for k in ks for c in acc[k]["cov"]])),
            width=float(np.mean([np.mean(acc[k]["w"]) / acc[k]["scale"] for k in ks])),
            n=len(ks),
        )
    if base in out:
        for meth in methods:
            rel = [out[meth]["per_series"][s] / out[base]["per_series"][s] for s in out[meth]["per_series"]]
            out[meth]["rel_gm"] = float(np.exp(np.mean(np.log(rel))))
    return out


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(REQUIRED))
        w.writeheader()
        for r in rows:
            if "lo" in r:
                w.writerow({k: (f"{r[k]:.10g}" if isinstance(r[k], float) else r[k]) for k in REQUIRED})


def read_csv(path):
    return [dict(r, origin=int(r["origin"]), h=int(r["h"]), point=float(r["point"]), lo=float(r["lo"]), hi=float(r["hi"]))
            for r in csv.DictReader(open(path, encoding="utf-8"))]


def f_ses(y, h):
    """Simple exponential smoothing; level starts at y[0]; alpha from GRID_A by least in-sample one-step
    squared error (first in grid order on ties)."""
    A = np.array(GRID_A)
    lv = np.full(A.size, y[0])
    sse = np.zeros(A.size)
    for t in range(1, len(y)):
        sse += (y[t] - lv) ** 2
        lv = A * y[t] + (1 - A) * lv
    return np.full(h, lv[int(np.argmin(sse))])


IMS_H = 6                                   # one hour ahead (six 10-minute records)
IMS_ORIGINS = list(range(300, 982 - IMS_H + 1, IMS_H))   # 300, 306, ..., 972: 113 origins
IMS_NCAL = 20
IMS_METHODS = {
    "naive": lambda y, h: f_naive(y, h, 1),
    "ses": f_ses,
    "ar6": lambda y, h: f_ar(y, h, 6),
    "gbm6": lambda y, h: f_gbm(y, h, 6),
}


def onset(y, base=300, k=6.0, w=6):
    """First record i at which the mean of the previous w records exceeds the mean of the first `base`
    records plus k sample standard deviations of them: a fixed rule, stated before scoring."""
    b = y[:base]
    thr = b.mean() + k * b.std(ddof=1)
    return next(i for i in range(w, len(y)) if y[i - w:i].mean() > thr), thr


def f_drift(y, h):
    """Drift method (FPP3 sec. 5.2): y_T + h (y_T - y_1)/(T - 1)."""
    return y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (len(y) - 1)


def f_drift_w(y, h, w):
    """Local drift: the drift method on the last w + 1 values only, a slope over the last w steps."""
    return f_drift(y[-(w + 1):], h)
