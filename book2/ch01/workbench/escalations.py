"""Load the chapter 1 escalation tickets as arrays.

Features known when the ticket arrives: hour, channel, tier, queue, words, refund, account_days, prior_30d.
handle_minutes is known only after the ticket is closed; it is added only when asked (leakage lab).
Categorical columns are one-hot encoded with a fixed list of categories, so the encoding learns nothing
from the data and needs no fitting.
"""
import csv
import datetime as dt
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PATH = HERE / "out" / "escalations.csv"
CATS = {"channel": ["email", "chat", "phone"], "tier": ["free", "pro", "team"],
        "queue": ["billing", "login", "shipping", "other"]}
NUMS = ["hour", "words", "refund", "account_days", "prior_30d"]


def rows():
    if not PATH.exists():
        import make_escalations
        make_escalations.write()
    return list(csv.DictReader(PATH.open(encoding="utf-8")))


def load(with_handle=False):
    rs = rows()
    names = list(NUMS) + [f"{c}={v}" for c, vs in CATS.items() for v in vs]
    X = [[float(r[c]) for c in NUMS] + [float(r[c] == v) for c, vs in CATS.items() for v in vs] for r in rs]
    if with_handle:
        names.append("handle_minutes")
        X = [x + [float(r["handle_minutes"])] for x, r in zip(X, rs)]
    y = np.array([int(r["escalated"]) for r in rs])
    groups = np.array([r["customer"] for r in rs])
    hours = np.array([24 * (dt.date.fromisoformat(r["created"]) - dt.date(2026, 1, 1)).days + int(r["hour"]) for r in rs])
    return np.array(X), y, names, groups, hours      # hours since 1 January 2026, 00:00: the time order
