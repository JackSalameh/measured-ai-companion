"""WB3.17-a total cost of ownership under uncertainty (chapter 17, Volume III): an API against self-hosting for P1.

Every input is a stated assumption with a distribution, except the token list prices, which are the mid-tier list
prices read on official pages on 9 December 2026 (USD 2 per million input tokens, USD 10 per million output tokens;
ledger L-537), multiplied by a factor for price changes over the planning horizon. Dollars per month.
"""
import math
import random

PRICE_IN, PRICE_OUT = 2.00, 10.00          # USD per million tokens, mid tier, read 9 Dec 2026 (L-537)

# name: (kind, parameters, label). tri = triangular(low, mode, high); logn = lognormal(median, log-sd)
ASSUME = {
    "volume":     ("logn", (60000, 0.5), "requests per month"),
    "tok_in":     ("tri", (1500, 2500, 4000), "input tokens per call"),
    "tok_out":    ("tri", (100, 150, 300), "output tokens per call"),
    "calls":      ("tri", (1.0, 1.3, 2.0), "model calls per request"),
    "price_f":    ("tri", (0.5, 0.9, 1.2), "API price factor over the horizon"),
    "rate":       ("tri", (60, 80, 110), "loaded cost of an hour of staff time"),
    "api_hours":  ("tri", (10, 20, 40), "staff hours a month, API option"),
    "rent":       ("tri", (1500, 2500, 4000), "rent of one inference server a month"),
    "capacity":   ("tri", (150000, 300000, 500000), "model calls one server handles a month"),
    "ops_hours":  ("tri", (30, 60, 120), "staff hours a month, self-hosted option"),
}


def draw(rng, kind, p):
    if kind == "tri":
        return rng.triangular(p[0], p[2], p[1])
    return p[0] * math.exp(p[1] * rng.gauss(0.0, 1.0))


def sample(n, seed=1701):
    rng = random.Random(seed)
    return [{k: draw(rng, *v[:2]) for k, v in ASSUME.items()} for _ in range(n)]


def per_request_api(x):
    return x["calls"] * (x["tok_in"] * PRICE_IN + x["tok_out"] * PRICE_OUT) * x["price_f"] / 1e6


def api_cost(x, volume=None):
    v = x["volume"] if volume is None else volume
    return v * per_request_api(x) + x["api_hours"] * x["rate"]


def self_cost(x, volume=None):
    v = x["volume"] if volume is None else volume
    servers = max(1, math.ceil(v * x["calls"] / x["capacity"]))
    return servers * x["rent"] + x["ops_hours"] * x["rate"]


def _parts(x):
    a = per_request_api(x)
    per_server = a * x["capacity"] / x["calls"] - x["rent"]       # API cost of a full server's calls, minus its rent
    fixed = (x["ops_hours"] - x["api_hours"]) * x["rate"]          # extra staff cost of self-hosting
    return a, per_server, fixed


def first_touch(x):
    """Smallest monthly volume at which self-hosting is no more expensive than the API, other inputs of x held.
    Self-hosting is flat on each block of capacity/calls requests (one server per block of capacity calls) while the
    API cost rises, so it holds somewhere on block k exactly when it holds at the block's end: k * per_server >= fixed.
    The next server can reverse the order again: see break_even."""
    a, per_server, fixed = _parts(x)
    if per_server >= fixed:
        k = 1
    elif per_server > 0:
        k = math.ceil(fixed / per_server)
        while k > 1 and (k - 1) * per_server >= fixed:             # guards against rounding in the ceiling
            k -= 1
        while k * per_server < fixed:
            k += 1
    else:
        return float("inf")
    return max((k * x["rent"] + fixed) / a, (k - 1) * x["capacity"] / x["calls"])


def break_even(x):
    """Break-even volume: the smallest volume above which self-hosting is never more expensive than the API.
    Block j holds throughout exactly when it holds at its start (the API line is lowest there), that is when
    (j - 1) * per_server >= rent + fixed. With per_server <= 0 that fails for large j, so there is none. Otherwise
    J is the first block that holds throughout; on block J - 1 it holds from the crossing to the block's end."""
    a, per_server, fixed = _parts(x)
    if per_server <= 0:
        return float("inf")
    if x["rent"] + fixed <= 0:
        return 0.0
    J = max(1, math.ceil(1 + (x["rent"] + fixed) / per_server))
    while J > 2 and (J - 2) * per_server >= x["rent"] + fixed:     # rounding guards
        J -= 1
    while (J - 1) * per_server < x["rent"] + fixed:
        J += 1
    k = J - 1
    return max((k * x["rent"] + fixed) / a, (k - 1) * x["capacity"] / x["calls"])


def quantile(xs, q):
    """Linear interpolation between order statistics; an infinite neighbor gives an infinite quantile."""
    s = sorted(xs)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    if math.isinf(s[hi]) or math.isinf(s[lo]):
        return float("inf")
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    for k, i in enumerate(order):
        r[i] = k + 1.0
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
