"""live13: the recorded code generation of chapter 13 (author's PC, local llama.cpp server; standard library only).

  python live13.py http://127.0.0.1:8080 out.jsonl
Ten samples for each of two prompts (vague, specified), temperature 0.8, seeds 1301 to 1310, at most 500 answer
tokens. Only the model's text is recorded; the code is run and tested later, in the workbench (wb2_13_a_spec.py).
"""
import json
import sys
import time
import urllib.request

from spec13 import PROMPT_SPEC, PROMPT_VAGUE

SEEDS = list(range(1301, 1311))


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as f:
        return json.load(f), time.time() - t


def main(root, out):
    root = root.rstrip("/")
    for _ in range(120):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out, "w", encoding="utf-8") as fo:
        for name, prompt in (("vague", PROMPT_VAGUE), ("spec", PROMPT_SPEC)):
            for seed in SEEDS:
                body = {"model": "local", "temperature": 0.8, "seed": seed, "max_tokens": 500,
                        "messages": [{"role": "user", "content": prompt}]}
                resp, lat = post(root + "/v1/chat/completions", body)
                fo.write(json.dumps({"prompt": name, "seed": seed, "text": resp["choices"][0]["message"]["content"],
                                     "finish": resp["choices"][0].get("finish_reason"),
                                     "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
                                     "latency_s": round(lat, 3), "when": stamp}) + "\n")
                fo.flush()
    print(f"live13: {2 * len(SEEDS)} samples written to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
