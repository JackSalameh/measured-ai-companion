"""WB2.13-a  Spec to tests: twenty recorded candidate implementations of decide_refund (ten from a vague prompt, ten
from the specification), each run against the acceptance tests of spec13.py.

Each candidate is model-written code, so it runs in a separate Python process (isolated mode, empty temporary folder,
5-second limit), never in this process. A candidate passes a test when it returns a tuple whose first item is the
expected decision; an exception, a timeout or another return value fails the test.
Run: python wb2_13_a_spec.py   (reads expected/recorded/run13_code.jsonl)
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

import spec13

HERE = pathlib.Path(__file__).parent
REC = HERE / "expected" / "recorded" / "run13_code.jsonl"

RUNNER = r'''
import json, sys
ns = {}
src = open(sys.argv[1], encoding="utf-8").read()
try:
    exec(compile(src, "candidate", "exec"), ns)
    f = ns["decide_refund"]
except Exception as e:
    print(json.dumps({"load": type(e).__name__})); sys.exit(0)
cases = json.load(open(sys.argv[2], encoding="utf-8"))
res = []
for args in cases:
    try:
        r = f(*args)
        res.append(r[0] if isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], str) else "bad return: " + repr(r)[:40])
    except Exception as e:
        res.append("exception: " + type(e).__name__)
print(json.dumps({"load": "ok", "res": res}))
'''


def code_of(text):
    """The Python code of a reply: the first fenced block if there is one, otherwise the whole reply."""
    m = re.search(r"```(?:python)?\n(.*?)```", text, flags=re.S)
    return m.group(1) if m else text


def pass_at_k(n, c, k):
    """Unbiased estimate of the chance that at least one of k samples passes, from n samples of which c pass
    (Chen et al. 2021): 1 - C(n - c, k) / C(n, k)."""
    import math
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def run_candidate(code):
    cases = [list(args) for _, args, _ in spec13.TESTS]
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "cand.py").write_text(code, encoding="utf-8")
        (d / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
        (d / "runner.py").write_text(RUNNER, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", "runner.py", "cand.py", "cases.json"], cwd=d, capture_output=True,
                               text=True, timeout=5)
            out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"load": "no output"}
        except subprocess.TimeoutExpired:
            out = {"load": "timeout"}
    return out


def evaluate():
    rows = [json.loads(x) for x in REC.read_text(encoding="utf-8").splitlines() if x.strip()]
    results = []
    for r in rows:
        out = run_candidate(code_of(r["text"]))
        passed = [out.get("load") == "ok" and got == want for got, (_, _, want) in zip(out.get("res", [None] * len(spec13.TESTS)), spec13.TESTS)]
        results.append({"prompt": r["prompt"], "seed": r["seed"], "load": out.get("load"), "res": out.get("res"),
                        "passed": passed, "finish": r["finish"], "tokens": r["completion_tokens"]})
    return results


def main():
    print(f"WB2.13-a  Spec to tests: {len(spec13.TESTS)} acceptance tests; reference implementation passes "
          f"{spec13.check_reference()}/{len(spec13.TESTS)}")
    for const in ("refuse", "auto", "person"):
        print(f"   a function that always answers {const!r} passes {sum(want == const for _, _, want in spec13.TESTS)} of {len(spec13.TESTS)}")
    res = evaluate()
    for prompt in ("vague", "spec"):
        sub = [r for r in res if r["prompt"] == prompt]
        loads = sum(r["load"] == "ok" for r in sub)
        full = sum(all(r["passed"]) for r in sub)
        per = [sum(r["passed"]) for r in sub]
        print(f"{prompt:<6} prompt: {len(sub)} candidates; code that loads and defines decide_refund {loads}; pass all tests {full};"
              f" tests passed per candidate " + " ".join(str(x) for x in per) + f"; mean {sum(per) / len(sub):.1f} of {len(spec13.TESTS)}")
        print(f"   answers cut at the token limit {sum(r['finish'] == 'length' for r in sub)}; mean answer tokens {sum(r['tokens'] for r in sub) / len(sub):.0f}")
        same = sum(1 for r in sub if r["load"] == "ok" and len(set(r["res"])) == 1)
        print(f"   candidates that give the same answer to all {len(spec13.TESTS)} tests {same}")
        kinds = {}
        for r in sub:
            if r["load"] != "ok":
                kinds["does not load: " + r["load"]] = kinds.get("does not load: " + r["load"], 0) + 1
                continue
            for x in r["res"]:
                if x.startswith("exception") or x.startswith("bad return"):
                    k = "exception " + x.split(": ", 1)[1] if x.startswith("exception") else "return value not a (decision, reason) pair"
                    kinds[k] = kinds.get(k, 0) + 1
        print("   failures other than a wrong decision: " + ("; ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "none"))
        print("   tests passed by how many candidates: " + "; ".join(
            f"{name} {sum(r['passed'][i] for r in sub)}" for i, (name, _, _) in enumerate(spec13.TESTS)))
    for prompt in ("vague", "spec"):
        sub = [r for r in res if r["prompt"] == prompt]
        c = sum(all(r["passed"]) for r in sub)
        print(f"pass@k ({prompt}, n = {len(sub)}, c = {c}): " + ", ".join(f"k={k} {pass_at_k(len(sub), c, k):.3f}" for k in (1, 5, 10)))
    print("pass@k for an example with n = 10, c = 2: " + ", ".join(f"k={k} {pass_at_k(10, 2, k):.3f}" for k in (1, 3, 5)))
    best = max(res, key=lambda r: (sum(r["passed"]), r["prompt"] == "spec", -r["seed"]))
    print(f"best candidate: {best['prompt']} prompt, seed {best['seed']}, {sum(best['passed'])}/{len(spec13.TESTS)};"
          f" fails: " + (", ".join(n for (n, _, _), ok in zip(spec13.TESTS, best["passed"]) if not ok) or "none"))


if __name__ == "__main__":
    main()
