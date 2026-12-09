"""live10: the recorded runs of chapter 10 against a local llama.cpp server (author's PC; replay files for everyone else).

  python live10.py embed  http://127.0.0.1:8080  out.jsonl   # server started with --embeddings --pooling mean
  python live10.py rerank http://127.0.0.1:8080  out.jsonl   # ordinary chat server
  python live10.py answer http://127.0.0.1:8080  out.jsonl   # ordinary chat server; needs the rerank file

embed   one vector per chunk (size 60, overlap 20) and per question, from /v1/embeddings
rerank  for each question, the 10 best chunks of the hybrid ranking (BM25 + LSA, fused by RRF) are scored by the model:
        probability of "yes" to "Does the passage contain the answer?", from the first token's top log-probabilities
answer  the 3 best chunks after reranking go into a prompt that asks for an answer citing passages as [1], [2], [3]
answer_hybrid  the same prompt with the 3 best chunks of the hybrid ranking, without reranking
planted        controlled contexts for three refund questions with the archived page or the community post
judge          the model checks whether each passage of a hybrid-run context supports that answer (P(yes))
Every request: temperature 0, seed 1000. Nothing is sent anywhere but the local server.
"""
import json
import math
import pathlib
import sys
import time
import urllib.request


HERE = pathlib.Path(__file__).parent
SIZE, OVERLAP, LSA_RANK, POOL, CONTEXT = 60, 20, 40, 10, 3
RERANK = ("Question: {q}\nPassage: {p}\n\nDoes the passage contain the answer to the question? Answer yes or no.")
JUDGE = ("Passage: {p}\n\nStatement: {a}\n\nDoes the passage support the statement? Answer yes or no.")
ANSWER = ("Answer the customer's question using only the numbered passages below. After each sentence, cite the "
          "passage you used as [1], [2] or [3]. If the passages do not contain the answer, say that you do not know."
          "\n\nPassages:\n{ctx}\n\nQuestion: {q}")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as f:
        return json.load(f), time.time() - t


def make_plan():
    """Run where NumPy is available: chunks and, per question, the hybrid ranking, written to plan10.json."""
    import rag10 as r
    docs, qs = r.load()
    ch = r.chunk(docs, SIZE, OVERLAP)
    texts = [c["text"] for c in ch]
    bm, ls = r.BM25(texts), r.LSA(texts, LSA_RANK)
    hybrid = {q["qid"]: r.rrf([r.ranking(bm.score(q["question"])), r.ranking(ls.score(q["question"]))]) for q in qs}
    (HERE / "plan10.json").write_text(json.dumps({"chunks": ch, "questions": qs, "hybrid": hybrid}, indent=0), encoding="utf-8")


def setup():
    """The live runs read plan10.json and need only the standard library."""
    p = json.loads((HERE / "plan10.json").read_text(encoding="utf-8"))
    return None, p["questions"], p["chunks"], {k: v for k, v in p["hybrid"].items()}


def ask(root, q, ids, ch):
    by = {c["id"]: c for c in ch}
    ctx = "\n".join(f"[{k}] {by[i]['text']}" for k, i in enumerate(ids, 1))
    body = {"model": "local", "temperature": 0, "seed": 1000, "max_tokens": 120,
            "messages": [{"role": "user", "content": ANSWER.format(ctx=ctx, q=q["question"])}]}
    resp, lat = post(root + "/v1/chat/completions", body)
    return {"qid": q["qid"], "context": ids, "text": resp["choices"][0]["message"]["content"], "latency_s": round(lat, 3)}


def p_yes(resp):
    """Probability mass of 'yes' (any case, with or without a leading space) among the first token's top choices."""
    top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes")


def main(argv):
    if argv[1] == "plan":
        make_plan()
        return
    mode, root, out = argv[1], argv[2].rstrip("/"), argv[3]
    for _ in range(120):                      # wait until the server has loaded the model (it answers 503 before)
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    docs, qs, ch, hybrid = setup()
    rows, stamp = [], time.strftime("%Y-%m-%dT%H:%M:%S")
    if mode == "embed":
        items = [("chunk", c["id"], c["text"]) for c in ch] + [("question", q["qid"], q["question"]) for q in qs]
        for kind, key, text in items:
            resp, lat = post(root + "/v1/embeddings", {"input": text, "model": "local"})
            rows.append({"kind": kind, "id": key, "vector": resp["data"][0]["embedding"], "latency_s": round(lat, 3)})
    elif mode == "rerank":
        for q in qs:
            for i in hybrid[q["qid"]][:POOL]:
                body = {"model": "local", "temperature": 0, "seed": 1000, "max_tokens": 1, "logprobs": True,
                        "top_logprobs": 10, "messages": [{"role": "user", "content": RERANK.format(q=q["question"], p=ch[i]["text"])}]}
                resp, lat = post(root + "/v1/chat/completions", body)
                rows.append({"qid": q["qid"], "chunk": ch[i]["id"], "p_yes": p_yes(resp), "latency_s": round(lat, 3)})
    elif mode == "answer":
        rr = [json.loads(x) for x in (HERE / "expected" / "recorded" / "run10_rerank.jsonl").read_text().splitlines() if x]
        for q in qs:
            scored = sorted((x for x in rr if x["qid"] == q["qid"]), key=lambda x: -x["p_yes"])
            ids = [x["chunk"] for x in scored[:CONTEXT]]
            ctx = "\n".join(f"[{k}] {next(c['text'] for c in ch if c['id'] == i)}" for k, i in enumerate(ids, 1))
            body = {"model": "local", "temperature": 0, "seed": 1000, "max_tokens": 120,
                    "messages": [{"role": "user", "content": ANSWER.format(ctx=ctx, q=q["question"])}]}
            resp, lat = post(root + "/v1/chat/completions", body)
            rows.append({"qid": q["qid"], "context": ids, "text": resp["choices"][0]["message"]["content"], "latency_s": round(lat, 3)})
    elif mode == "answer_hybrid":
        for q in qs:
            ids = [ch[i]["id"] for i in hybrid[q["qid"]][:CONTEXT]]
            rows.append(ask(root, q, ids, ch))
    elif mode == "planted":
        # Controlled contexts for the three refund questions: the relevant chunk, a trap chunk (archived page X01 or
        # community post X02) and an unrelated chunk, with the trap first and then last.
        by = {c["id"]: c for c in ch}
        for qid in ("Q01", "Q02", "Q03"):
            q = next(x for x in qs if x["qid"] == qid)
            rel = next(c["id"] for c in ch if c["doc"] == q["doc"] and q["fact"] in c["text"])
            for trap in ("X01-0", "X02-0"):
                for order in ("trap first", "trap last"):
                    ids = [trap, rel, "D07-0"] if order == "trap first" else [rel, "D07-0", trap]
                    rows.append({**ask(root, q, ids, ch), "trap": trap, "order": order})
    elif mode == "judge":
        # The model as a support checker: for each answer of the hybrid run and each passage in its context,
        # P(yes) to "Does the passage support the statement?" (compared with the rule-based check in WB2.10-b).
        by = {c["id"]: c for c in ch}
        ans = [json.loads(x) for x in (HERE / "expected" / "recorded" / "run10_answer_hybrid.jsonl").read_text().splitlines() if x]
        for a in ans:
            for k, cid in enumerate(a["context"], 1):
                body = {"model": "local", "temperature": 0, "seed": 1000, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
                        "messages": [{"role": "user", "content": JUDGE.format(p=by[cid]["text"], a=a["text"])}]}
                resp, lat = post(root + "/v1/chat/completions", body)
                rows.append({"qid": a["qid"], "passage": k, "chunk": cid, "p_yes": p_yes(resp), "latency_s": round(lat, 3)})
    else:
        sys.exit("mode: embed, rerank, answer, answer_hybrid, planted or judge")
    with urllib.request.urlopen(root + "/props", timeout=60) as f:
        props = json.load(f)
    meta = {"mode": mode, "when": stamp, "model_path": props.get("model_path"), "n_ctx": props["default_generation_settings"]["n_ctx"]}
    pathlib.Path(out).write_text("\n".join(json.dumps({**x, **meta}) for x in rows) + "\n", encoding="utf-8")
    print(f"live10 {mode}: {len(rows)} rows written to {out}")


if __name__ == "__main__":
    main(sys.argv)
