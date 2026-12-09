"""make_eval14: the evaluation material of chapter 14, built from chapter 10's help centre (seed 1010).

Writes eval14.json:
  questions  the 36 questions of chapter 10 with their planted facts, each with its provenance and its split
             (dev: odd question numbers; held-out: even), and its retrieved context (the top 3 of BM25 + LSA)
  pairs      judge pairs with labels known by construction, each to be shown in both orders:
             correct   "Answer: <fact>." against the same sentence with a wrong value      (label: the correct one)
             length    the correct sentence against the same sentence plus two filler sentences (label: tie)
             self      the model's own correct answer from chapter 10 against the author's sentence (label: tie)
Standard library only (the file is copied to the author's PC for the recorded run). Run: python make_eval14.py
"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
CH10 = HERE.parents[1] / "ch10" / "workbench"
FILLER = (" We are always happy to help with questions like this one. Our help centre explains this and many other "
          "topics in more detail, and its articles are reviewed regularly.")


def wrong_value(fact, others):
    """A wrong value of the same form: numbers doubled (times shifted by three hours); other facts swapped."""
    m = re.match(r"^(\d+):(\d+)$", fact)
    if m:
        return f"{(int(m.group(1)) - 3) % 24:02d}:{m.group(2)}"
    m = re.match(r"^(\d+)(\.\d+)?(.*)$", fact)
    if m:
        x = float(m.group(1) + (m.group(2) or ""))
        y = x * 2
        txt = f"{y:.2f}" if m.group(2) else f"{int(y)}"
        return txt + m.group(3)
    return others[(others.index(fact) + 1) % len(others)]


def main():
    plan = json.loads((CH10 / "plan10.json").read_text(encoding="utf-8"))
    chunks = plan["chunks"]
    rec = [json.loads(x) for x in (CH10 / "expected" / "recorded" / "run10_answer_hybrid.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    own = {r["qid"]: r["text"] for r in rec}
    nonnum = [q["fact"] for q in plan["questions"] if not re.match(r"^\d", q["fact"])]
    questions, pairs = [], []
    for q in plan["questions"]:
        n = int(q["qid"][1:])
        ctx = [chunks[i]["id"] for i in plan["hybrid"][q["qid"]][:3]]
        questions.append(dict(q, split="dev" if n % 2 else "held-out", context=ctx,
                              provenance="chapter 10, make_docs10.py seed 1010; fact planted in document " + q["doc"]))
        right = f"Answer: {q['fact']}."
        bad = f"Answer: {wrong_value(q['fact'], nonnum)}."
        assert bad != right
        pairs.append({"id": f"{q['qid']}-correct", "qid": q["qid"], "kind": "correct", "x": right, "y": bad, "label": "x"})
        pairs.append({"id": f"{q['qid']}-length", "qid": q["qid"], "kind": "length", "x": right, "y": right + FILLER, "label": "tie"})
        text = own.get(q["qid"], "")
        if q["fact"].lower() in text.lower():
            pairs.append({"id": f"{q['qid']}-self", "qid": q["qid"], "kind": "self", "x": right, "y": text, "label": "tie"})
    (HERE / "eval14.json").write_text(json.dumps({"questions": questions, "pairs": pairs, "chunks": chunks}, indent=1), encoding="utf-8")
    kinds = {}
    for p in pairs:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"make_eval14: {len(questions)} questions (dev {sum(q['split'] == 'dev' for q in questions)}, held-out "
          f"{sum(q['split'] == 'held-out' for q in questions)}); {len(pairs)} judge pairs {kinds}, each shown in both orders")


if __name__ == "__main__":
    main()
