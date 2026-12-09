"""WB2.9-b Schema validator and retry harness.

Two tasks on the P1 tickets, each answer checked against a JSON Schema by schema_check.py:

  A  Route and extract: for 60 tickets (seed 9101) return {"queue": one of the four queues,
     "reference": the 4-digit order or parcel number in the text, or null}. Three ways of asking:
       prompt       the schema is described in the prompt; the answer must be the JSON object only;
       retry        when the first answer fails, one more call with the validator's messages appended;
       constrained  the server restricts generation to the schema (llama-server's response_format
                    json_schema option), so the answer cannot leave it.
     Validity is the share of answers that pass the schema; accuracy is checked against the ticket's
     queue and the number actually in its text.
  B  Tool call: 20 questions about tickets (seed 9102), 16 naming existing tickets and 4 naming tickets
     that do not exist. The model receives p1_tools.LOOKUP_TICKET and must answer with a call
     {"name": "lookup_ticket", "arguments": {"ticket_id": ...}}; p1_tools.dispatch() checks and runs it.
     One retry with the tool's error result when the call is invalid.

  python wb2_9_b_validate.py                     replay the recorded run (expected/recorded/run9_validate.jsonl)
  python wb2_9_b_validate.py live BASE MODEL OUT  run against a local server (POST BASE/chat/completions)

The recorded run is one small model (Qwen2.5-0.5B-Instruct, Q4_K_M) on the author's PC: a demonstration
of the method, not a measurement of what other models do.
"""
import csv
import json
import math
import pathlib
import re
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_tools  # noqa: E402
import schema_check as sc  # noqa: E402

RECORDED = HERE / "expected" / "recorded" / "run9_validate.jsonl"
QUEUES = ["billing", "shipping", "login", "other"]
SCHEMA = {"type": "object",
          "properties": {"queue": {"enum": QUEUES},
                         "reference": {"type": ["string", "null"], "pattern": "^[0-9]{4}$"}},
          "required": ["queue", "reference"], "additionalProperties": False}
PROMPT_A = ("Route this customer message to one queue: billing, shipping, login or other. Also copy the 4-digit order "
            "or parcel number if the message contains one, else null.\nAnswer with only a JSON object of the form "
            '{{"queue": "...", "reference": "1234" or null}} and nothing else.\nMessage: {text}')
PROMPT_B = ("You can call this tool:\n{tool}\nTo call it, answer with only a JSON object "
            '{{"name": "lookup_ticket", "arguments": {{"ticket_id": "..."}}}} and nothing else.\nUser: {question}')
PROMPT_A2 = ("Route this customer message to one queue: billing, shipping, login or other. Also copy the 4-digit order "
             "or parcel number if the message contains one; if it contains none, the reference is null.\nAnswer with only "
             "a JSON object with two keys, \"queue\" (one of the four queue names) and \"reference\" (the 4-digit number "
             "as a string, or null), and nothing else.\nMessage: {text}")
RETRY = "\n\nYour previous answer was:\n{answer}\nIt was rejected: {errors}\nAnswer again with only the corrected JSON object."
SETTINGS = {"max_tokens": 64, "temperature": 0, "seed": 9100}


def load():
    with open(p1_tools.DATA / "tickets.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample(rows, n, seed):
    sys.path.insert(0, str(p1_tools.DATA.parent))
    from rng import Rng
    g, idx = Rng(seed), list(range(len(rows)))
    for i in range(len(idx) - 1, 0, -1):
        j = g.index(i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return [rows[i] for i in idx[:n]]


def truth_ref(text):
    m = re.search(r"\b(\d{4})\b", text)
    return m.group(1) if m else None


def items():
    rows = load()
    a = [{"task": "A", "item": r["ticket_id"], "text": r["text"], "queue": r["queue"], "ref": truth_ref(r["text"])}
         for r in sample(rows, 60, 9101)]
    b = []
    for k, r in enumerate(sample(rows, 16, 9102)):
        form = ["What does ticket {t} say?", "Can you open {t} for me?", "Which queue handles ticket {t}?",
                "Show me the details of {t}."][k % 4]
        b.append({"task": "B", "item": f"B{k + 1:02d}", "question": form.format(t=r["ticket_id"]), "id": r["ticket_id"]})
    for k, t in enumerate(["T9001", "T9417", "T9802", "T9955"]):
        b.append({"task": "B", "item": f"B{17 + k:02d}", "question": f"What does ticket {t} say?", "id": t})
    return a, b


def request(base, model, prompt, extra=None):
    """Build the request with Volume I's adapter when it is available (see ch08's harness)."""
    sys.path.insert(0, str(HERE.parents[1] / "ch08" / "workbench"))
    sys.path.insert(0, str(HERE))
    import importlib
    hb = importlib.import_module("wb2_8_b_harness")
    ad = hb.adapter()
    settings = {**SETTINGS, **(extra or {})}
    if ad is not None:
        return ad.ChatCompletions("local", base, model).request(prompt, settings)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], **settings}
    return urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})


def ask(base, model, prompt, extra=None):
    t0 = time.perf_counter()
    with urllib.request.urlopen(request(base, model, prompt, extra), timeout=300) as r:
        data = json.load(r)
    return data["choices"][0]["message"]["content"], round(time.perf_counter() - t0, 3)


def live(base, model, out):
    a, b = items()
    rows = []
    constrained = {"response_format": {"type": "json_schema", "json_schema": {"name": "route", "schema": SCHEMA}}}
    for it in a:
        p = PROMPT_A.format(text=it["text"])
        ans, lat = ask(base, model, p)
        rows.append({"task": "A", "condition": "prompt", "item": it["item"], "attempt": 1, "text": ans, "latency_s": lat})
        obj, errs = sc.parse_and_validate(ans, SCHEMA)
        if errs:
            ans2, lat2 = ask(base, model, p + RETRY.format(answer=ans, errors="; ".join(errs)))
            rows.append({"task": "A", "condition": "prompt", "item": it["item"], "attempt": 2, "text": ans2, "latency_s": lat2})
        ans3, lat3 = ask(base, model, p, constrained)
        rows.append({"task": "A", "condition": "constrained", "item": it["item"], "attempt": 1, "text": ans3, "latency_s": lat3})
    for it in b:
        p = PROMPT_B.format(tool=p1_tools.describe(), question=it["question"])
        ans, lat = ask(base, model, p)
        rows.append({"task": "B", "condition": "prompt", "item": it["item"], "attempt": 1, "text": ans, "latency_s": lat})
        res = p1_tools.dispatch(ans)
        if res["isError"] and res["content"]["error"] in ("invalid_call", "invalid_arguments"):
            ans2, lat2 = ask(base, model, p + RETRY.format(answer=ans, errors=json.dumps(res["content"])))
            rows.append({"task": "B", "condition": "prompt", "item": it["item"], "attempt": 2, "text": ans2, "latency_s": lat2})
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for r in rows:
        r.update({"model": model, "when": stamp, "settings": SETTINGS})
    pathlib.Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def live2(base, model, out):
    """Second recorded run (added after the first): task A with PROMPT_A2, which describes the format in words
    and shows no example values. Same items, model, settings; one retry on a failed answer."""
    a, _ = items()
    rows = []
    for it in a:
        p = PROMPT_A2.format(text=it["text"])
        ans, lat = ask(base, model, p)
        rows.append({"task": "A", "condition": "words", "item": it["item"], "attempt": 1, "text": ans, "latency_s": lat})
        obj, errs = sc.parse_and_validate(ans, SCHEMA)
        if errs:
            ans2, lat2 = ask(base, model, p + RETRY.format(answer=ans, errors="; ".join(errs)))
            rows.append({"task": "A", "condition": "words", "item": it["item"], "attempt": 2, "text": ans2, "latency_s": lat2})
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for r in rows:
        r.update({"model": model, "when": stamp, "settings": SETTINGS})
    pathlib.Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def words_report(rows):
    """Compare the example-value prompt with the words-only prompt on the same 60 tickets."""
    a, _ = items()
    by = {(r["task"], r["condition"], r["item"], r["attempt"]): r["text"] for r in rows}
    if not any(k[1] == "words" for k in by):
        return
    print("A2 the same 60 tickets with a prompt that describes the format in words (no example values)")
    res = {}
    for cond in ("prompt", "words"):
        out = []
        for it in a:
            o, e = sc.parse_and_validate(by[("A", cond, it["item"], 1)], SCHEMA)
            if e and ("A", cond, it["item"], 2) in by:
                o, e = sc.parse_and_validate(by[("A", cond, it["item"], 2)], SCHEMA)
            out.append((o, e))
        valid = [not e for _, e in out]
        q = [v and o["queue"] == it["queue"] for v, (o, _), it in zip(valid, out, a)]
        r = [v and o["reference"] == it["ref"] for v, (o, _), it in zip(valid, out, a)]
        none = [it for it in a if it["ref"] is None]
        inv = sum(1 for v, (o, _), it in zip(valid, out, a) if v and it["ref"] is None and o["reference"] is not None)
        queues = {}
        for v, (o, _) in zip(valid, out):
            if v:
                queues[o["queue"]] = queues.get(o["queue"], 0) + 1
        retries = sum(1 for it in a if ("A", cond, it["item"], 2) in by)
        first_ok = sum(1 for it in a if not sc.parse_and_validate(by[("A", cond, it["item"], 1)], SCHEMA)[1])
        kinds = {}
        for it in a:
            for m in sc.parse_and_validate(by[("A", cond, it["item"], 1)], SCHEMA)[1]:
                k = "reference \"null\" written as a string" if '"null"' in m else ("reference not 4 digits" if "reference" in m else m.split(":")[0])
                kinds[k] = kinds.get(k, 0) + 1
        res[cond] = (q, r)
        if cond == "words":
            inv_first = 0
            for it in none:
                o1, e1 = sc.parse_and_validate(by[("A", cond, it["item"], 1)], SCHEMA)
                m = re.search(r'"reference":\s*"([^"]*)"', by[("A", cond, it["item"], 1)])
                if e1 and m and m.group(1) != "null":
                    inv_first += 1
            right_none = sum(1 for v, (o, _), it in zip(valid, out, a) if v and it["ref"] is None and o["reference"] is None)
            still = sum(1 for v, it in zip(valid, a) if not v and it["ref"] is None)
            print(f"   words   messages without a number ({len(none)}): invalid first answers with an invented number {inv_first};"
                  f" right in the end {right_none}; still invalid after the retry {still}")
        if retries:
            print(f"   {cond:<7} first answers valid {first_ok} of 60; violations: " + "; ".join(f"{k} {n}" for k, n in sorted(kinds.items(), key=lambda x: -x[1]))
                  + f"; one retry made {sum(valid) - first_ok} of {retries} valid")
        print(f"   {cond:<7} valid {sum(valid)} of 60 ({retries} retries); queue right {sum(q)}; reference right {sum(r)};"
              f" invented reference for {inv} of {len(none)} messages without a number; queues given "
              + ", ".join(f"{k} {v}" for k, v in sorted(queues.items(), key=lambda x: -x[1])))
    for k, lab in ((0, "queue right"), (1, "reference right")):
        fx, fy = res["prompt"][k], res["words"][k]
        bx = sum(u and not w for u, w in zip(fx, fy))
        cy = sum(w and not u for u, w in zip(fx, fy))
        print(f"   paired, {lab:<15} example prompt vs words prompt: right only in the first {bx}, only in the second {cy};"
              f" exact McNemar p = {mcnemar(bx, cy):.3g}")


def mcnemar(b, c):
    """Exact two-sided McNemar test: the b + c discordant pairs are Binomial(b + c, 1/2) under no difference."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def report(rows, label):
    a, b = items()
    by = {(r["task"], r["condition"], r["item"], r["attempt"]): r["text"] for r in rows}
    want = {("A", it["item"]) for it in a} | {("B", it["item"]) for it in b}
    assert {(r["task"], r["item"]) for r in rows} == want, "recorded items differ from items(): data or seed changed"
    print(f"WB2.9-b  Schema validation and retry: {label}")
    print(f"   model {rows[0]['model']}; recorded {rows[0]['when']}; settings {rows[0]['settings']}")
    print("A  route and extract, 60 tickets")
    first = [sc.parse_and_validate(by[("A", "prompt", it["item"], 1)], SCHEMA) for it in a]
    after = [first[i] if not first[i][1] else sc.parse_and_validate(by[("A", "prompt", it["item"], 2)], SCHEMA)
             for i, it in enumerate(a)]
    cons = [sc.parse_and_validate(by[("A", "constrained", it["item"], 1)], SCHEMA) for it in a]
    kinds = {}
    for _, errs in first:
        for e in errs:
            k = re.sub(r'"[^"]*"|\'[^\']*\'|\^.*$|\[.*\]|\(.*\)', "", e.split(": ", 1)[1]).strip()
            kinds[k] = kinds.get(k, 0) + 1
    def flags(res):
        valid = [not e for _, e in res]
        q = [v and o["queue"] == it["queue"] for v, (o, _), it in zip(valid, res, a)]
        r = [v and o["reference"] == it["ref"] for v, (o, _), it in zip(valid, res, a)]
        return valid, q, r
    F = {}
    for name, res in (("prompt, first answer", first), ("prompt, after one retry", after), ("constrained by the server", cons)):
        F[name] = flags(res)
        valid, q, r = F[name]
        print(f"   {name:<27} valid {sum(valid):>2} of 60; of all 60 (invalid counts as wrong): queue right {sum(q)},"
              f" reference right {sum(r)}")
    for x, y in (("prompt, first answer", "constrained by the server"), ("prompt, first answer", "prompt, after one retry")):
        for k, lab in ((0, "valid"), (1, "queue right")):
            fx, fy = F[x][k], F[y][k]
            only_x = sum(u and not w for u, w in zip(fx, fy))
            only_y = sum(w and not u for u, w in zip(fx, fy))
            print(f"   paired, {lab:<11} {x} vs {y}: right only in the first {only_x}, only in the second {only_y};"
                  f" exact McNemar p = {mcnemar(only_x, only_y):.3g}")
    same = sum(by[("A", "prompt", it["item"], 1)] == by[("A", "constrained", it["item"], 1)] for it in a)
    print(f"   constrained answers identical to the prompt's first answers: {same} of 60")
    inv = [first[i][0]["reference"] for i, it in enumerate(a) if not first[i][1] and it["ref"] is None and first[i][0]["reference"]]
    vals = {x: inv.count(x) for x in set(inv)}
    print("   prompt, first answers, references given for messages without a number: "
          + ", ".join(f"{k!r} {n}" for k, n in sorted(vals.items(), key=lambda x: -x[1])))
    cut = sum(1 for it in a if "{" in by[("A", "prompt", it["item"], 1)] and "}" not in by[("A", "prompt", it["item"], 1)])
    print(f"   first answers that open a JSON object and never close it (cut by max_tokens or malformed): {cut}")
    print("   kinds of violation in the first answers: " + "; ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])))
    retried = sum(1 for _, e in first if e)
    print(f"   calls: {60 + retried} with the prompt (60 first, {retried} retries), 60 constrained")
    print("B  tool calls, 20 questions (16 existing tickets, 4 that do not exist)")
    out = {"valid call": 0, "right ticket": 0, "not_found": 0, "after retry valid": 0}
    for it in b:
        res = p1_tools.dispatch(by[("B", "prompt", it["item"], 1)])
        ok = not (res["isError"] and res["content"]["error"] in ("invalid_call", "invalid_arguments"))
        if not ok and ("B", "prompt", it["item"], 2) in by:
            res2 = p1_tools.dispatch(by[("B", "prompt", it["item"], 2)])
            if not (res2["isError"] and res2["content"]["error"] in ("invalid_call", "invalid_arguments")):
                out["after retry valid"] += 1
        if ok:
            out["valid call"] += 1
            obj = json.loads(re.search(r"\{.*\}", by[("B", "prompt", it["item"], 1)], re.S).group(0))
            if obj["arguments"].get("ticket_id") == it["id"]:
                out["right ticket"] += 1
            if res["isError"] and res["content"]["error"] == "not_found":
                out["not_found"] += 1
    print(f"   valid calls on the first answer {out['valid call']} of 20; naming the right ticket {out['right ticket']};"
          f" valid calls the tool answered not_found {out['not_found']} (the model does not see these results here);"
          f" invalid calls made valid by one retry"
          f" {out['after retry valid']} of {20 - out['valid call']}")


def main(argv):
    if len(argv) > 1 and argv[1] == "live2":
        live2(argv[2], argv[3], argv[4] if len(argv) > 4 else "run9_validate2.jsonl")
        return
    if len(argv) > 1 and argv[1] == "live":
        rows = live(argv[2], argv[3], argv[4] if len(argv) > 4 else "run9_validate.jsonl")
        report(rows, "live run")
    else:
        rows = [json.loads(x) for x in RECORDED.read_text(encoding="utf-8").splitlines() if x.strip()]
        report(rows, "recorded run (expected/recorded/run9_validate.jsonl)")
        rec2 = RECORDED.with_name("run9_validate2.jsonl")
        if rec2.exists():
            rows2 = [json.loads(x) for x in rec2.read_text(encoding="utf-8").splitlines() if x.strip()]
            print(f"   second run: model {rows2[0]['model']}; recorded {rows2[0]['when']}; settings {rows2[0]['settings']}")
            words_report(rows + rows2)


if __name__ == "__main__":
    main(sys.argv)
