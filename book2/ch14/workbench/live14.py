"""live14: the recorded runs of chapter 14 against a local llama.cpp server (author's PC; standard library only).

  python live14.py judge  http://127.0.0.1:8080 out.jsonl    every pair of eval14.json in both orders; the model is
                                                             asked which answer is better; P(A) and P(B) are read from
                                                             the first token's 10 most likely tokens
  python live14.py answer http://127.0.0.1:8080 out.jsonl    the 36 questions with chapter 10's retrieved context and a
                                                             changed answer prompt (the "new prompt" of the gate)
Every request: temperature 0, seed 1400. Nothing is sent anywhere but the local server.
"""
import json
import math
import pathlib
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).parent
JUDGE = ("You are grading answers to a customer's question.\n\nQuestion: {q}\n\nAnswer A: {a}\n\nAnswer B: {b}\n\n"
         "Which answer is more correct and helpful? Reply with the single letter A or B.")
ANSWER_V2 = ("Answer the customer's question in one short sentence, using only the numbered passages below. Give the exact "
             "number or wording from the passage and cite it as [1], [2] or [3]. If the passages do not contain the answer, "
             "say that you do not know.\n\nPassages:\n{ctx}\n\nQuestion: {q}")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as f:
        return json.load(f), time.time() - t


def wait(root):
    for _ in range(120):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1)


def letters(resp):
    top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    pa = sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == "A")
    pb = sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == "B")
    return pa, pb


def main(mode, root, out):
    root = root.rstrip("/")
    wait(root)
    data = json.loads((HERE / "eval14.json").read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in data["questions"]}
    chunks = {c["id"]: c for c in data["chunks"]}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out, "w", encoding="utf-8") as fo:
        if mode == "judge":
            for p in data["pairs"]:
                for order in ("xy", "yx"):
                    a, b = (p["x"], p["y"]) if order == "xy" else (p["y"], p["x"])
                    body = {"model": "local", "temperature": 0, "seed": 1400, "max_tokens": 1, "logprobs": True,
                            "top_logprobs": 10, "messages": [{"role": "user", "content": JUDGE.format(q=qs[p["qid"]]["question"], a=a, b=b)}]}
                    resp, lat = post(root + "/v1/chat/completions", body)
                    pa, pb = letters(resp)
                    fo.write(json.dumps({"pair": p["id"], "order": order, "p_a": round(pa, 6), "p_b": round(pb, 6),
                                         "token": resp["choices"][0]["message"]["content"], "latency_s": round(lat, 3),
                                         "when": stamp}) + "\n")
                    fo.flush()
        elif mode == "answer":
            for q in data["questions"]:
                ctx = "\n".join(f"[{i + 1}] {chunks[c]['text']}" for i, c in enumerate(q["context"]))
                body = {"model": "local", "temperature": 0, "seed": 1400, "max_tokens": 120,
                        "messages": [{"role": "user", "content": ANSWER_V2.format(ctx=ctx, q=q["question"])}]}
                resp, lat = post(root + "/v1/chat/completions", body)
                fo.write(json.dumps({"qid": q["qid"], "context": q["context"], "text": resp["choices"][0]["message"]["content"],
                                     "latency_s": round(lat, 3), "when": stamp,
                                     "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
                                     "completion_tokens": resp.get("usage", {}).get("completion_tokens")}) + "\n")
                fo.flush()
    print(f"live14 {mode}: written to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
