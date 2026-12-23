"""WB3.15-b regime table: a dated table generated from regimes15.json, with a staleness check.

The table is only as current as its 'checked' dates. Edit the data file, never the printed table.
"""
import datetime as dt
import json
import pathlib

H = pathlib.Path(__file__).resolve().parent
REQUIRED = ("region", "instrument", "kind", "approach", "status", "key_date", "ledger", "checked")


def load(name="regimes15.json"):
    return json.loads((H / name).read_text(encoding="utf-8"))


def validate(data):
    errs = []
    for i, r in enumerate(data["rows"]):
        for k in REQUIRED:
            if not r.get(k):
                errs.append(f"row {i}: missing {k}")
        for k in ("key_date", "checked"):
            try:
                dt.date.fromisoformat(r.get(k, ""))
            except (ValueError, TypeError):
                errs.append(f"row {i}: {k} is not an ISO date")
    return errs


def stale(data, on):
    lim = dt.timedelta(days=data["max_age_days"])
    return [r for r in data["rows"] if on - dt.date.fromisoformat(r["checked"]) > lim]


def table(data):
    rows = sorted(data["rows"], key=lambda r: (r["region"], r["key_date"]))
    out = ["| Region | Instrument | Kind | Status | Key date |",
           "|:---|:---|:---|:---|:---|"]
    for r in rows:
        out.append(f"| {r['region']} | {r['instrument']} | {r['kind']} | {r['status']} | {r['key_date']} |")
    return "\n".join(out)
