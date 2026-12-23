"""live17: the five Provider Panel tasks of Volume I chapter 9 sent to a local llama.cpp server on the author's PC,
through the OpenAI-compatible chat endpoint, recorded in the Replay format of WB1.9-b (standard library only).

  python live17.py http://127.0.0.1:8080 panel_tasks.json backend_label model_label out.jsonl
"""
import json
import sys
import time
import urllib.request


def main(root, tasks_path, label, model_label, out):
    d = json.load(open(tasks_path, encoding="utf-8"))
    s = d["settings"]
    for _ in range(180):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    with open(out, "w", encoding="utf-8") as fo:
        for t in d["tasks"]:
            body = {"model": model_label, "messages": [{"role": "user", "content": t["prompt"]}],
                    "temperature": s["temperature"], "max_tokens": s["max_tokens"], "seed": 1700}
            req = urllib.request.Request(root + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=300) as f:
                r = json.load(f)
            dt = time.time() - t0
            u = r.get("usage", {})
            fo.write(json.dumps({"backend": label, "task": t["id"], "text": r["choices"][0]["message"]["content"],
                                 "model": r.get("model", model_label), "input_tokens": u.get("prompt_tokens"),
                                 "output_tokens": u.get("completion_tokens"), "latency_s": round(dt, 3),
                                 "finish_reason": r["choices"][0].get("finish_reason"),
                                 "note": "RECORDED 2026-12-21 on the author's PC (i7-7700HQ, 4 threads), llama.cpp b13026 "
                                         "llama-server, temperature 0, max_tokens 300, seed 1700"},
                                ensure_ascii=False) + "\n")
            print(t["id"], round(dt, 2), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
