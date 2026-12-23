"""WB3.7-c: checking the recorded maintenance reports (Volume III, chapter 7). Standard library only.

The 40 reports in recorded/reports.jsonl were generated once on the author's PC by run_reports7.py
(Qwen2.5-0.5B-Instruct, Q8_0 GGUF, llama.cpp server, temperature 0.7, top-p 0.95, seeds 7300..7319,
at most 320 tokens). This script does not call any model: it re-checks the recorded text.

Acceptance rule used in the chapter. A report is accepted when
  1. every number in it is a number from the facts (or, in slots mode, from the slot descriptions,
     for example the 80 of "80% forecast intervals");
  2. it uses no slot name that is not a fact (slots mode);
  3. it states the alarm time and the lead time: in free mode the strings 03:22 and 74.7, in slots
     mode the slots {alarm_time} and {lead_time_hours};
  4. it finished before the 320-token limit (a report cut at the limit is incomplete, and the cut can
     split a number: free runs 5 and 19 end in "08:" and "20").
Rules 1 to 3 are counted first, then rule 4 is added.
Passing the rule says nothing about whether each number is attached to the right quantity."""
import hashlib
import json
import os
import re

import report7 as R

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "recorded", "reports.jsonl")
SHA = "2af73810d3324a02db7a5cc36b117b0b3d583b9c86e1efd36ba44c998846eb0b"
CAP = 320


def load():
    raw = open(REC, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA, "recorded reports changed"
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def check(r, facts):
    allowed = R.allowed(facts)
    desc = {t for d in R.DESCRIPTIONS.values() for t in R.numbers(d)}
    if r["mode"] == "free":
        bad = [t for t in R.numbers(r["text"]) if t not in allowed and t.replace(",", "") not in allowed]
        unknown, slots = [], []
        key = "03:22" in r["text"] and "74.7" in r["text"]
    else:
        filled, unknown, own = R.fill_slots(r["text"], facts)
        bad = [t for t in own if t not in desc]
        slots = R.SLOT.findall(r["text"])
        key = "alarm_time" in slots and "lead_time_hours" in slots
    return {"bad": bad, "unknown": unknown, "slots": len(slots), "key": key,
            "accepted": not bad and not unknown and key, "capped": r["tokens"] >= CAP}


def main():
    facts = R.load_facts(os.path.join(HERE, "expected", "facts7.json"))
    reps = load()
    print("WB3.7-c: checking 40 recorded maintenance reports (no model is called)")
    print(f"  recorded file SHA-256 {SHA[:16]}..., {len(reps)} reports")
    out = {}
    for mode in ("free", "slots"):
        rs = sorted([r for r in reps if r["mode"] == mode], key=lambda r: r["run"])
        cs = [check(r, facts) for r in rs]
        out[mode] = cs
        print(f"\nmode {mode}: {len(rs)} reports, {sum(c['capped'] for c in cs)} stopped at the {CAP}-token limit, "
              f"median {sorted(r['tokens'] for r in rs)[len(rs) // 2]} tokens")
        for r, c in zip(rs, cs):
            print(f"  run {r['run']:2d}  tokens {r['tokens']:3d}  slots {c['slots']:2d}  "
                  f"unsupported {','.join(c['bad']) or '-':<28} unknown {','.join(c['unknown']) or '-':<6} "
                  f"key facts {'yes' if c['key'] else 'no ':<3}  {'ACCEPT' if c['accepted'] else 'reject'}")
        nb = sum(bool(c["bad"]) for c in cs)
        print(f"  reports with an unsupported number: {nb} of {len(cs)}")
        if mode == "slots":
            print(f"  reports that used no slot at all: {sum(c['slots'] == 0 for c in cs)} of {len(cs)}")
        print(f"  reports missing a key fact: {sum(not c['key'] for c in cs)} of {len(cs)}")
        print(f"  accepted under rules 1-3: {sum(c['accepted'] for c in cs)} of {len(cs)}")
        print(f"  accepted and finished before the limit (rules 1-4): "
              f"{sum(c['accepted'] and not c['capped'] for c in cs)} of {len(cs)}")
    print("\nAn accepted report can still be wrong in meaning. Slots run 5, accepted, ends with:")
    r5 = [r for r in reps if r["mode"] == "slots" and r["run"] == 5][0]
    s = r5["text"]
    i = s.find("**Summary:**")
    print("  " + s[i:i + 200].replace("\n", " "))
    print("  (the report also states the alarm, so 'no ... drift detected' contradicts it)")
    r7 = [r for r in reps if r["mode"] == "free" and r["run"] == 7][0]["text"]
    print("Free run 7, accepted under rules 1-3, ends with a claim that is in no fact:")
    print("  " + r7[r7.find("**Action:**"):].strip())
    return out


if __name__ == "__main__":
    main()
