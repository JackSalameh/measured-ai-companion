"""Recorded report runs of chapter 7 (Volume III) against the local llama.cpp server on the author's PC
(Qwen2.5-0.5B-Instruct Q8_0, D42); standard library only, nothing leaves the PC.

  python run_reports7.py http://127.0.0.1:8080 facts7.json out_dir

Writes reports.jsonl: 20 runs of each mode (free, slots), temperature 0.7, top-p 0.95, seed 7300 + run,
at most 320 tokens, with the Qwen2.5 chat template written out."""
import json
import pathlib
import sys
import time
import urllib.request

import report7 as R


def template(user):
    return f"<|im_start|>system\n{R.SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def wait(root):
    for _ in range(180):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("server not ready")


def gen(root, prompt, seed):
    body = {"prompt": template(prompt), "n_predict": 320, "temperature": 0.7, "top_p": 0.95, "seed": seed,
            "cache_prompt": False, "stop": ["<|im_end|>"]}
    req = urllib.request.Request(root + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as f:
        r = json.load(f)
    return {"text": r["content"], "tokens": r.get("tokens_predicted"), "seconds": round(time.time() - t, 3)}


def main(root, facts_path, out):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    root = root.rstrip("/")
    wait(root)
    facts = R.load_facts(facts_path)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "reports.jsonl", "w", encoding="utf-8") as f:
        for mode, make in (("free", R.prompt_free), ("slots", R.prompt_slots)):
            for run in range(20):
                r = gen(root, make(facts), 7300 + run)
                r.update(mode=mode, run=run, seed=7300 + run, stamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
                f.write(json.dumps(r) + "\n")
                f.flush()


if __name__ == "__main__":
    main(*sys.argv[1:4])
