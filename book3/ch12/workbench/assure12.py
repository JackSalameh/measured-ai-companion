"""Assurance cases as files: claims (goals), strategies, solutions (references to evidence files), contexts,
assumptions and justifications, after the core elements of the GSN Community Standard v3, plus two book additions:
every solution names the evidence file, its SHA-256 digest and the script that produces it, and the case records
its residual risks with an owner who accepts each one.

check() applies the rules a machine can apply:
  - supported-by links only goal->goal, goal->strategy, goal->solution, strategy->goal (GSN v3, Table 1:2-2);
  - in-context-of links only from a goal or a strategy to a context, assumption or justification;
  - every node reachable from the top goal, no cycles;
  - every goal and strategy supported, or marked undeveloped;
  - every solution's evidence file exists, its digest matches, and its producing script exists;
  - every residual risk has an owner and a decision.
It cannot judge whether an argument is convincing; that is the reviewer's work."""
import hashlib
import json
import pathlib

import sys

sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402

ROOT = SP.ROOT
SUPPORT = {("goal", "goal"), ("goal", "strategy"), ("goal", "solution"), ("strategy", "goal")}
CONTEXT_FROM = {"goal", "strategy"}
CONTEXT_TO = {"context", "assumption", "justification"}


def sha(path):
    return hashlib.sha256(SP.at(path).read_bytes()).hexdigest()


def solution(nid, text, path, script):
    return {"id": nid, "type": "solution", "text": text,
            "evidence": {"path": path, "sha256": sha(path), "script": script}}


def check(case, root=None):
    """root: a folder holding copies at their logical paths; None reads the repository itself."""
    at = SP.at if root is None else (lambda rel: root / rel)
    nodes = {n["id"]: n for n in case["nodes"]}
    problems = []
    for n in case["nodes"]:
        for t in n.get("supportedBy", []):
            if t not in nodes:
                problems.append(f"{n['id']}: supported by unknown node {t}")
            elif (n["type"], nodes[t]["type"]) not in SUPPORT:
                problems.append(f"{n['id']} ({n['type']}) supported by {t} ({nodes[t]['type']}): not allowed")
        for t in n.get("inContextOf", []):
            if t not in nodes:
                problems.append(f"{n['id']}: in context of unknown node {t}")
            elif n["type"] not in CONTEXT_FROM or nodes[t]["type"] not in CONTEXT_TO:
                problems.append(f"{n['id']} ({n['type']}) in context of {t} ({nodes[t]['type']}): not allowed")
        if n["type"] in ("goal", "strategy") and not n.get("supportedBy") and not n.get("undeveloped"):
            problems.append(f"{n['id']}: {n['type']} with no support and not marked undeveloped")
        if n["type"] == "solution":
            ev = n.get("evidence", {})
            p = at(ev.get("path", ""))
            if not ev.get("path") or not p.is_file():
                problems.append(f"{n['id']}: evidence file missing ({ev.get('path')})")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != ev.get("sha256"):
                problems.append(f"{n['id']}: evidence digest does not match ({ev['path']})")
            if not ev.get("script") or not at(ev["script"]).is_file():
                problems.append(f"{n['id']}: producing script missing ({ev.get('script')})")
    # reachability and cycles from the top goal
    seen, stack, on_path = set(), [], set()

    def visit(i):
        if i in on_path:
            problems.append(f"cycle through {i}")
            return
        if i in seen or i not in nodes:
            return
        seen.add(i)
        on_path.add(i)
        for t in nodes[i].get("supportedBy", []) + nodes[i].get("inContextOf", []):
            visit(t)
        on_path.discard(i)
    visit(case["top"])
    for i in nodes:
        if i not in seen:
            problems.append(f"{i}: not reachable from the top goal")
    for r in case.get("residual_risks", []):
        if not r.get("owner") or r.get("decision") not in ("accepted", "rejected", "open"):
            problems.append(f"residual risk {r.get('id')}: owner or decision missing")
    counts = {}
    for n in case["nodes"]:
        counts[n["type"]] = counts.get(n["type"], 0) + 1
    undeveloped = [n["id"] for n in case["nodes"] if n.get("undeveloped")]
    return {"ok": not problems, "problems": problems, "counts": counts, "undeveloped": undeveloped,
            "risks": [(r["id"], r["decision"]) for r in case.get("residual_risks", [])]}


def save(case, path):
    pathlib.Path(path).write_text(json.dumps(case, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
