"""Governance dossier for P1 and its checker (WB3.14-b, chapter 14, Volume III).

A dossier is a list of claims. Each claim names its evidence: files in the repository, each with the SHA-256 digest
recorded when the dossier was assembled. The checker refuses a claim without evidence, evidence that is missing or
whose digest changed, and any compliance claim (complies, certified, conforms, fully ...) that rests only on the
organization's own documents: such a claim needs an attestation by an outside party, recorded as evidence of type
'attestation'."""
import hashlib
import json
import pathlib
import re

import sys

sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402

ROOT = SP.ROOT
COMPLIANCE = re.compile(r"\b(compl(y|ies|iant|iance)|certified|certifies|conform(s|ity|ant)|fully|guarantee[sd]?)\b", re.I)


def sha(path):
    return hashlib.sha256(SP.at(path).read_bytes()).hexdigest()


def assemble(claims):
    """claims: list of (id, text, [paths], kind). Records the current digest of every evidence file."""
    return {"system": "P1 helpdesk", "claims": [
        {"id": i, "text": t, "evidence": [{"path": p, "sha256": sha(p), "type": k} for p in ps]} for i, t, ps, k in claims]}


def check(dossier):
    errs = []
    for c in dossier["claims"]:
        ev = c.get("evidence", [])
        if not ev:
            errs.append(f"{c['id']}: claim has no evidence")
        for e in ev:
            f = SP.at(e["path"])
            if not f.exists():
                errs.append(f"{c['id']}: evidence {e['path']} does not exist")
            elif hashlib.sha256(f.read_bytes()).hexdigest() != e["sha256"]:
                errs.append(f"{c['id']}: evidence {e['path']} changed since the dossier was assembled")
        if COMPLIANCE.search(c["text"]) and not any(e.get("type") == "attestation" for e in ev):
            errs.append(f"{c['id']}: compliance claim without an outside attestation: {c['text'][:60]!r}")
    return errs
