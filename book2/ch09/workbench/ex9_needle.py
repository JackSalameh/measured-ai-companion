"""ex9_needle: does the position of a fact in a long context matter? A small test on one small model.

The context is the first L tickets of the frozen P1 data, one per line ("T0123 | text"), for L = 80, 160
and 360 tickets. For each length, 20 questions ask for the 4-digit number in one ticket: for each of 5 target
positions (0, 25, 50, 75 and 100% of the context), 4 tickets with a number near it, chosen
in turn so the 20 tickets are distinct. An answer is right when the first stand-alone 4-digit number in it is the
ticket's number (a ticket identifier such as T0123 does not count). The run records the model's token count
of each context (llama-server /tokenize) and the server's context size (/props, n_ctx), and stops if a
prompt would not fit. With 4 questions per cell the table is descriptive, not a test.

  python ex9_needle.py                         replay the recorded run (expected/recorded/run9_needle.jsonl)
  python ex9_needle.py live BASE MODEL OUT     run against a local server (BASE ends in /v1)

A demonstration on one small model (Qwen2.5-0.5B-Instruct, Q4_K_M), not a measurement of other models.
"""
import json
import pathlib
import re
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wb2_9_b_validate as wv  # noqa: E402

RECORDED = HERE / "expected" / "recorded" / "run9_needle.jsonl"
LENGTHS = (80, 160, 360)
NUM = re.compile(r"(?<![\w])\d{4}(?![\w])")
POSITIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
QUESTION = "\n\nWhich 4-digit number appears in ticket {t}? Answer with the number only."


def plan():
    rows = wv.load()
    out = []
    for L in LENGTHS:
        ctx = rows[:L]
        with_num = [(i, r) for i, r in enumerate(ctx) if wv.truth_ref(r["text"])]
        used, picks = set(), {pos: [] for pos in POSITIONS}
        for _ in range(4):                      # round robin: each position takes its nearest free ticket in turn
            for pos in POSITIONS:
                i, r = min((x for x in with_num if x[0] not in used), key=lambda x: (abs(x[0] - pos * (L - 1)), x[0]))
                used.add(i)
                picks[pos].append((i, r))
        for pos in POSITIONS:
            for i, r in sorted(picks[pos], key=lambda x: x[0]):
                out.append({"L": L, "pos": pos, "index": i, "rel": round(i / (L - 1), 3), "ticket": r["ticket_id"],
                            "answer": wv.truth_ref(r["text"])})
    return out


def context(L):
    return "Support tickets:\n" + "\n".join(f"{r['ticket_id']} | {r['text']}" for r in wv.load()[:L])


def live(base, model, out):
    rows = []
    root = base.rstrip("/").rsplit("/v1", 1)[0]
    ntok = {}
    with urllib.request.urlopen(root + "/props", timeout=60) as r:
        n_ctx = json.load(r)["default_generation_settings"]["n_ctx"]
    for L in LENGTHS:
        req = urllib.request.Request(root + "/tokenize", json.dumps({"content": context(L)}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ntok[L] = len(json.load(r)["tokens"])
        if ntok[L] + 100 > n_ctx:
            sys.exit(f"context of {L} tickets is {ntok[L]} tokens; server window n_ctx = {n_ctx}: start it with a larger -c")
    for q in plan():
        ans, lat = wv.ask(base, model, context(q["L"]) + QUESTION.format(t=q["ticket"]), {"max_tokens": 12})
        rows.append({**q, "text": ans, "latency_s": lat, "context_tokens": ntok[q["L"]], "n_ctx": n_ctx})
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for r in rows:
        r.update({"model": model, "when": stamp})
    pathlib.Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def report(rows, label):
    print(f"ex9_needle  Position of a fact in the context: {label}")
    print(f"   model {rows[0]['model']}; recorded {rows[0]['when']}; server window {rows[0]['n_ctx']} tokens; 4 distinct tickets per cell")
    assert [(r["L"], r["ticket"]) for r in rows] == [(q["L"], q["ticket"]) for q in plan()], "recorded run does not match plan()"
    print("   tickets  tokens   right at position 0%  25%  50%  75% 100%   all")
    for L in LENGTHS:
        rs = [r for r in rows if r["L"] == L]
        cells = []
        for pos in POSITIONS:
            c = [r for r in rs if r["pos"] == pos]
            right = sum((NUM.search(r["text"]) or [None])[0] == r["answer"] for r in c)
            cells.append(f"{right}/{len(c)}")
        tot = sum((NUM.search(r["text"]) or [None])[0] == r["answer"] for r in rs)
        print(f"   {L:>7} {rs[0]['context_tokens']:>7}                      " + "  ".join(f"{c:>3}" for c in cells) + f"   {tot}/{len(rs)}")
    cols = []
    for pos in POSITIONS:
        c = [r for r in rows if r["pos"] == pos]
        cols.append(f"{sum((NUM.search(r['text']) or [None])[0] == r['answer'] for r in c)}/{len(c)}")
    print("   all lengths                            " + "  ".join(f"{c:>4}" for c in cols))
    first2 = NUM.findall(context(LENGTHS[0]))[:2]
    r0 = [r for r in rows if r["pos"] == 0.0 and (NUM.search(r["text"]) or [None])[0] == r["answer"]]
    print(f"   right answers at 0% that are one of the first two numbers of the context ({', '.join(first2)}):"
          f" {sum(r['answer'] in first2 for r in r0)} of {len(r0)}")
    # What the wrong answers were: another number of the context (and whether from its first three tickets) or none
    kinds = {"right": 0, "one of the first 3 numbers of the context": 0, "other number of the context": 0, "number not in the context": 0,
             "no 4-digit number": 0}
    for r in rows:
        got = (NUM.search(r["text"]) or [None])[0]
        nums = NUM.findall(context(r["L"]))
        if got == r["answer"]:
            kinds["right"] += 1
        elif got is None:
            kinds["no 4-digit number"] += 1
        elif got in nums[:3]:
            kinds["one of the first 3 numbers of the context"] += 1
        elif got in nums:
            kinds["other number of the context"] += 1
        else:
            kinds["number not in the context"] += 1
    print("   all 60 answers: " + "; ".join(f"{k} {v}" for k, v in kinds.items()))


def main(argv):
    if len(argv) > 1 and argv[1] == "live":
        report(live(argv[2], argv[3], argv[4] if len(argv) > 4 else "run9_needle.jsonl"), "live run")
    else:
        report([json.loads(x) for x in RECORDED.read_text(encoding="utf-8").splitlines() if x.strip()],
               "recorded run (expected/recorded/run9_needle.jsonl)")


if __name__ == "__main__":
    main(sys.argv)
