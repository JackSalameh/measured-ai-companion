"""Risk register and impact assessment for P1, with checkers (chapter 14, Volume III).

Scores: likelihood and severity on 1-5 scales, score = likelihood x severity (book convention; NIST AI 100-1 defines
risk as a composite of probability and magnitude and prescribes no tolerance, so the tolerance below is P1's own).
Treatments as in NIST AI RMF practice: mitigate, transfer, avoid, accept."""
import datetime as dt
import json
import pathlib

import sys

sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402

ROOT = SP.ROOT
TOLERANCE = 8                     # P1's stated tolerance: residual score above 8 may not be accepted without sign-off
TREATMENTS = {"mitigate", "transfer", "avoid", "accept"}
ART27 = ["process", "period_and_frequency", "affected_persons", "specific_risks", "human_oversight",
         "measures_and_complaints"]


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def check_register(reg, today):
    errs = []
    for r in reg["risks"]:
        rid = r["id"]
        for k in ("risk", "owner", "treatment", "likelihood", "severity", "review_by"):
            if not r.get(k):
                errs.append(f"{rid}: missing {k}")
        if r.get("treatment") not in TREATMENTS:
            errs.append(f"{rid}: unknown treatment {r.get('treatment')!r}")
        for k in ("likelihood", "severity", "residual_likelihood", "residual_severity"):
            if k in r and not 1 <= r[k] <= 5:
                errs.append(f"{rid}: {k} out of range")
        if not all(isinstance(r.get(k), int) for k in ("likelihood", "severity")):
            continue
        res = r.get("residual_likelihood", r["likelihood"]) * r.get("residual_severity", r["severity"])
        if r.get("status") == "open":
            if not r.get("due") or dt.date.fromisoformat(r["due"]) < today:
                errs.append(f"{rid}: open item without a future due date")
        elif r.get("treatment") == "mitigate":
            if not r.get("evidence"):
                errs.append(f"{rid}: mitigated without evidence")
            for e in r.get("evidence", []):
                if not SP.at(e).exists():
                    errs.append(f"{rid}: evidence {e} does not exist")
        if res > TOLERANCE and not r.get("signed_off_by"):
            errs.append(f"{rid}: residual score {res} above tolerance {TOLERANCE} without sign-off")
        if r.get("treatment") == "accept" and not r.get("decision"):
            errs.append(f"{rid}: accepted without a written decision")
        if r.get("review_by") and dt.date.fromisoformat(r["review_by"]) < today:
            errs.append(f"{rid}: review date {r['review_by']} has passed")
    return errs


def check_impact(ia, reg):
    errs = [f"impact assessment: section {k} is empty" for k in ART27 if not ia.get(k)]
    ids = {r["id"] for r in reg["risks"]}
    for x in ia.get("specific_risks", []):
        if x.get("register_id") not in ids:
            errs.append(f"impact assessment: risk {x.get('text', '?')[:40]!r} has no register entry")
    return errs


def open_items(reg):
    return [r["id"] for r in reg["risks"] if r.get("status") == "open"]


def scores(reg):
    out = []
    for r in reg["risks"]:
        out.append((r["id"], r["likelihood"] * r["severity"],
                    r.get("residual_likelihood", r["likelihood"]) * r.get("residual_severity", r["severity"]),
                    r["treatment"], r["owner"]))
    return out
