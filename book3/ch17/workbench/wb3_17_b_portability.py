"""WB3.17-b: portability test. The same P1 code is run through the adapter of Volume I (WB1.9-b) on three recorded
providers and everything that differs is tabulated.

Back ends (all Replay, so the test needs no network): 'claude', the recorded agent-session answers of 23 Nov 2026
(Volume I chapter 9); 'local-q4_k_m' and 'local-q8_0', a 0.5-billion-parameter open model in two quantizations,
recorded on the author's PC on 21 Dec 2026 through llama.cpp's chat-completions endpoint (live17.py).
The 'application' is the code P1 would run on each answer: strict JSON parsing, a label from the allowed set,
a number, the length limit, and the fields it logs (token counts, latency, model identifier).
"""
import json
import pathlib
import re
import sys

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B1CH09 = SP.volume(1) / "ch09" / "workbench"
sys.path.insert(0, str(B1CH09))
import wb1_9_b_adapter as ad  # noqa: E402

TASKS = json.loads((B1CH09 / "panel_tasks.json").read_text(encoding="utf-8"))
BACKENDS = [("claude", "replay_claude_2026-11-23.jsonl"),
            ("local-q4_k_m", "replay_qwen_q4_k_m_2026-12-21.jsonl"),
            ("local-q8_0", "replay_qwen_q8_0_2026-12-21.jsonl")]
LABELS = {"billing", "delivery", "account", "product", "other"}


def contract(task, r):
    """What P1's own code needs from an answer, item by item (True = met)."""
    out = {}
    if task["id"] == "T1-extract":
        try:
            json.loads(r.text)
            out["JSON parses as sent"] = True
        except json.JSONDecodeError:
            out["JSON parses as sent"] = False
        m = re.search(r"\{.*\}", r.text, flags=re.S)          # tolerant: the object inside any code fence
        try:
            j = json.loads(m.group()) if m else None
        except json.JSONDecodeError:
            j = None
        out["total is a number"] = isinstance(j, dict) and isinstance(j.get("total"), (int, float))
        out["date is YYYY-MM-DD"] = isinstance(j, dict) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(j.get("date", ""))) is not None
    if task["id"] == "T2-classify":
        out["label in the allowed set"] = r.text.strip().strip(".").lower() in LABELS
    if task["id"] == "T3-arithmetic":
        out["answer is a bare number"] = ad.number_in(r.text) is not None and r.text.strip().replace(".", "", 1).isdigit()
    out["token counts reported"] = r.input_tokens is not None and r.output_tokens is not None
    out["latency reported"] = r.latency_s is not None
    return out


def main():
    rows = {}
    for label, f in BACKENDS:
        b = ad.Replay(H / f, label)
        for t in TASKS["tasks"]:
            r = b.complete(t["prompt"], TASKS["settings"], t["id"])
            rows[(label, t["id"])] = (ad.check(t, r.text), contract(t, r), r.model)
    print("WB3.17-b  Portability test: one application, three recorded providers")
    print(f"  {'task':15s} {'check: ' + ' / '.join(b for b, _ in BACKENDS)}")
    for t in TASKS["tasks"]:
        print(f"  {t['id']:15s} " + " / ".join(rows[(b, t['id'])][0] for b, _ in BACKENDS))
    items = []
    for t in TASKS["tasks"]:
        for k in rows[("claude", t["id"])][1]:
            if k in ("token counts reported", "latency reported") and t["id"] != "T1-extract":
                continue
            items.append((t["id"], k, [rows[(b, t["id"])][1][k] for b, _ in BACKENDS]))
    print("  contract items (claude / q4 / q8):")
    for tid, k, v in items:
        print(f"    {tid:15s} {k:28s} " + " / ".join("yes" if x else "no" for x in v))
    USAGE = ("token counts reported", "latency reported")
    content = [(tid, k, v) for tid, k, v in items if k not in USAGE]
    swap = [(tid, k) for tid, k, v in content if v[0] != v[1]]
    print(f"  content items that change when claude is swapped for local-q4_k_m: {len(swap)} of {len(content)} "
          f"(usage fields not counted: the vendor recording, made in an agent session, has none)")
    chk = [t["id"] for t in TASKS["tasks"] if rows[("claude", t["id"])][0] != rows[("local-q4_k_m", t["id"])][0]]
    print(f"  automatic checks that change: {len(chk)} of 5 ({', '.join(chk)})")
    q = [(tid, k) for tid, k, v in content if v[1] != v[2]]
    chk2 = [t["id"] for t in TASKS["tasks"] if rows[("local-q4_k_m", t["id"])][0] != rows[("local-q8_0", t["id"])][0]]
    print(f"  q4_k_m to q8_0 (same model, other quantization): {len(q)} content items and "
          f"{len(chk2)} checks change ({', '.join(chk2) or 'none'})")
    print("  model identifiers: " + "; ".join(rows[(b, 'T1-extract')][2] for b, _ in BACKENDS))


if __name__ == "__main__":
    main()
