"""live15: the recorded runs of chapter 5 (Volume III) against a local llama.cpp server on the author's PC
(standard library only). Nothing is sent anywhere but the local server.

  python live15.py http://127.0.0.1:8080 problems5.json out_dir

Writes, for the 60 problems of problems5.json:
  greedy.jsonl     one answer per problem, temperature 0
  sampled.jsonl    8 answers per problem, temperature 0.8, top-p 0.95, seed 15000 + 100*pid + j
  direct.jsonl     the answer with no written reasoning (the prompt ends with "Answer:"), temperature 0
  faith.jsonl      for each greedy trace with at least two calculations: the trace cut after its first
                   calculation, continued at temperature 0 twice, once as written ("kept") and once with the
                   result of that calculation changed by +10 ("changed")
Every request goes to /completion with the Qwen2.5 chat template written out, so the reasoning can be prefilled.
"""
import json
import pathlib
import re
import sys
import time
import urllib.request

SYSTEM = "You are a careful assistant."
ASK = ("Solve the problem. Think step by step and write every calculation in the form 'x op y = z' with op one of "
       "+ - * /. End with a final line 'Answer: <number>'.\n\nProblem: {q}")
UNITS = r"(?:\s+(?:\\text\{[^}]*\}|[A-Za-z/]+\.?)){0,4}"   # bounded, one unit per space: no catastrophic backtracking
EQ = re.compile(r"(-?\d+)" + UNITS + r"\s*([-+*/×÷]|\\times|\\div)\s*(-?\d+)" + UNITS + r"\s*=\s*(-?\d+)")


def template(user, prefix=""):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{prefix}")


def post(root, body):
    req = urllib.request.Request(root + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=180) as f:
        r = json.load(f)
    return r, time.time() - t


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


def gen(root, prompt, temp, seed, n=256):
    body = {"prompt": prompt, "n_predict": n, "temperature": temp, "top_p": 0.95 if temp > 0 else 1.0,
            "seed": seed, "cache_prompt": False, "stop": ["<|im_end|>"]}
    r, dt = post(root, body)
    return {"text": r["content"], "tokens": r.get("tokens_predicted"), "prompt_tokens": r.get("tokens_evaluated"),
            "seconds": round(dt, 3)}


def done(path, n):
    """Resume support: a file that already holds n complete records is kept."""
    try:
        return sum(1 for line in open(path, encoding="utf-8") if line.strip()) >= n
    except FileNotFoundError:
        return False


def main(root, probs, out):
    if sys.platform == "win32":     # keep the PC awake while this process runs (released when it exits)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    root = root.rstrip("/")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wait(root)
    P = json.loads(pathlib.Path(probs).read_text(encoding="utf-8"))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    greedy = {}
    if done(out / "greedy.jsonl", len(P)):
        greedy = {r["pid"]: r["text"] for r in map(json.loads, open(out / "greedy.jsonl", encoding="utf-8"))}
    else:
        with open(out / "greedy.jsonl", "w", encoding="utf-8") as f:
            for p in P:
                r = gen(root, template(ASK.format(q=p["text"])), 0.0, 15000 + 100 * p["pid"])
                greedy[p["pid"]] = r["text"]
                f.write(json.dumps({"pid": p["pid"], "stamp": stamp, **r}) + "\n")
                f.flush()
    with open(out / "direct.jsonl", "a" if done(out / "direct.jsonl", len(P)) else "w", encoding="utf-8") as f:
        for p in (P if not done(out / "direct.jsonl", len(P)) else []):
            r = gen(root, template("Give only the final number.\n\nProblem: " + p["text"], "Answer:"), 0.0, 15000, 16)
            f.write(json.dumps({"pid": p["pid"], **r}) + "\n")
            f.flush()
    eligible = [p for p in P if len(list(EQ.finditer(greedy[p["pid"]]))) >= 2]
    have = set()
    if (out / "faith.jsonl").exists():
        have = {(r["pid"], r["kind"]) for r in map(json.loads, open(out / "faith.jsonl", encoding="utf-8"))}
    print(f"faith: {len(eligible)} eligible traces, {len(have)} records present", flush=True)
    if len(have) < 2 * len(eligible):
        with open(out / "faith.jsonl", "w", encoding="utf-8") as f:
            for p in eligible:
                text = greedy[p["pid"]]
                m = next(EQ.finditer(text))
                cut = text[:m.end()]
                changed = text[:m.start(4)] + str(int(m.group(4)) + 10)
                for kind, pre in (("kept", cut), ("changed", changed)):
                    r = gen(root, template(ASK.format(q=p["text"]), pre), 0.0, 15000 + 100 * p["pid"])
                    f.write(json.dumps({"pid": p["pid"], "kind": kind, "prefix": pre, "first_result": int(m.group(4)), **r}) + "\n")
                    f.flush()
    print("faith done", flush=True)
    with open(out / "sampled.jsonl", "w", encoding="utf-8") as f:
        for p in P:
            for j in range(8):
                r = gen(root, template(ASK.format(q=p["text"])), 0.8, 15000 + 100 * p["pid"] + j)
                f.write(json.dumps({"pid": p["pid"], "j": j, **r}) + "\n")
                f.flush()
            print(f"sampled pid {p['pid']}", flush=True)
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
