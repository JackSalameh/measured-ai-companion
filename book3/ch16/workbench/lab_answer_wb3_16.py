"""Lab answer, chapter 16 (Volume III): change every character of one saved log line in turn and count how
often the change is caught: by the JSON parser, by the chain, or not at all. Run after wb3_16_a_log.py."""
import json
import pathlib

import evlog16 as ev

H = pathlib.Path(__file__).resolve().parent
lines = (H / "out" / "p3_evidence_log.jsonl").read_text(encoding="utf-8").splitlines()
head = json.loads(lines[-1])["hash"]
line = lines[3]                                             # entry 4, the reviewer's record
parse = chain = missed = 0
for i, ch in enumerate(line):
    new = "x" if ch != "x" else "y"
    t = lines[:3] + [line[:i] + new + line[i + 1:]] + lines[4:]
    try:
        log = [json.loads(x) for x in t]
    except json.JSONDecodeError:
        parse += 1
        continue
    if ev.verify(log, head=head):
        chain += 1
    else:
        missed += 1
print(f"characters in the line: {len(line)}")
print(f"caught by the parser: {parse}; caught by the chain: {chain}; missed: {missed}")
