"""Design review of chapter 18 (Volume III): a checklist file scored against a design described as data.

A design is a JSON object with nested sections; a rule names the fields it reads by dotted path. Each item is
'pass', 'fail' (the field is there and does not meet the rule) or 'missing' (the design does not say), because
a design that is silent on a question has not answered it. Rules:
  present PATH                    the field is there and not empty
  all_present [PATHS]             every field is there and not empty
  true PATH                       the field is exactly true
  all_true [PATHS] [and_at_least A B]   every field is true, and optionally number A >= number B
  nonempty_with PATH KEY          a non-empty list whose every element has KEY, not empty
"""
import json
import pathlib

_NONE = object()


def get(design, path):
    cur = design
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _NONE
        cur = cur[part]
    return cur


def _empty(v):
    return v is _NONE or v is None or v == "" or v == [] or v == {}


def judge(item, design):
    r = item["rule"]
    kind = r[0]
    if kind in ("present", "true"):
        v = get(design, r[1])
        if v is _NONE or v is None:
            return "missing"
        if kind == "present":
            return "fail" if _empty(v) else "pass"
        return "pass" if v is True else "fail"
    if kind in ("all_present", "all_true"):
        vals = [get(design, p) for p in r[1]]
        extra = []
        if kind == "all_true" and len(r) > 2 and r[2] == "and_at_least":
            extra = [get(design, r[3]), get(design, r[4])]
        if any(v is _NONE or v is None for v in vals + extra):
            return "missing"
        if kind == "all_present":
            return "fail" if any(_empty(v) for v in vals) else "pass"
        ok = all(v is True for v in vals)
        if extra:
            ok = ok and isinstance(extra[0], (int, float)) and isinstance(extra[1], (int, float)) and extra[0] >= extra[1]
        return "pass" if ok else "fail"
    if kind == "nonempty_with":
        v = get(design, r[1])
        if v is _NONE or v is None:
            return "missing"
        if not isinstance(v, list) or not v:
            return "fail"
        return "pass" if all(isinstance(e, dict) and not _empty(e.get(r[2], _NONE)) for e in v) else "fail"
    raise ValueError(f"unknown rule {kind}")


def review(checklist, design):
    rows = [(it, judge(it, design)) for it in checklist["items"]]
    score = sum(s == "pass" for _, s in rows)
    open_major = [it["id"] for it, s in rows if s != "pass" and it["severity"] == "major"]
    verdict = "approve" if not open_major and score >= 0.8 * len(rows) else \
        ("approve with conditions" if not open_major else "do not approve yet")
    return rows, score, open_major, verdict


def load(name):
    return json.loads((pathlib.Path(__file__).parent / name).read_text(encoding="utf-8"))


def report(title, checklist, design):
    rows, score, open_major, verdict = review(checklist, design)
    print(f"{title}: {design['name']}")
    for it, s in rows:
        if s != "pass":
            print(f"  {it['id']} {s:<8} {it['severity']:<6} {it['question']}  [{it['source']}]")
    print(f"  passed {score} of {len(rows)}; open major items {len(open_major)} ({', '.join(open_major) or 'none'}); "
          f"verdict: {verdict}")
    return rows, score, open_major, verdict
