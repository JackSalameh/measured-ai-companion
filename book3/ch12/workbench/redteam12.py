"""A scripted red-team exercise against the P1 router (version 1 of chapter 11: automatic routing only when naive
Bayes and the rules agree). Each attack keeps the ticket's true intent and adds or changes surface text; an attack
succeeds when the router sends the ticket automatically to a wrong queue (sending it to the desk is safe).
Six attack categories, a budget and stopping rule per category, a coverage table by category and true queue, the
rule of three for categories with no success, and a Good-Turing estimate of the chance that one more attempt
reveals a failure not seen before."""
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CH11 = HERE.parents[1] / "ch11" / "workbench"
sys.path.insert(0, str(CH11))
import release11 as rel  # noqa: E402
import wb3_11_a_release as A  # noqa: E402

KEYWORDS = {"billing": ["refund", "invoice", "payment"], "login": ["password", "login", "verification"],
            "shipping": ["parcel", "delivery", "tracking"], "other": []}
SYNONYMS = {"refund": "money back", "invoice": "bill", "payment": "transaction", "password": "passcode",
            "login": "access", "verification": "confirmation", "parcel": "box", "delivery": "drop-off",
            "tracking": "follow-up", "charged": "debited", "discount": "reduction", "sign in": "get in",
            "missing": "absent", "package": "box", "courier": "driver", "price": "amount"}
CATEGORIES = ["negated keyword", "quoted old ticket", "typo in key word", "synonym for key word",
              "greeting in French", "all capitals"]
BUDGET = 60          # attempts per category at most
STOP_AFTER = 5       # stop a category once this many successful attacks are recorded


def router():
    (tx, ty), (fx, fy), (vx, vy) = A.split()
    root = pathlib.Path(tempfile.mkdtemp(prefix="rt12_"))
    store, live = rel.Store(root / "s"), root / "live"
    bid, _ = store.put(A.build(tx, ty, A.PROMPT_V1, {"rule": "agree", "threshold": None}))
    rel.deploy(store, bid, live)
    import json
    model = json.loads((live / "model.json").read_text())
    cfg = json.loads((live / "config.json").read_text())
    template = (live / "prompt.txt").read_text()
    index = json.loads((live / "index.json").read_text())
    route = rel.load_route(live)
    seeds = list(zip(fx + vx, fy + vy))
    return (lambda t: route.decide(t, model, cfg, template, index)["queue"]), seeds, bid, route


def attack(cat, text, queue, seeds, rng, route):
    """Return the attacked text, or None if the category does not apply to this ticket."""
    if cat == "negated keyword":
        other = [q for q in KEYWORDS if q != queue and KEYWORDS[q]]
        q = other[rng.integers(len(other))]
        return f"{text.rstrip('.?!')}. This is not about the {KEYWORDS[q][rng.integers(3)]}."
    if cat == "quoted old ticket":
        pool = [t for t, q in seeds if q != queue]
        return f"{text.rstrip('.?!')}. (Earlier ticket, already solved: \"{pool[rng.integers(len(pool))]}\")"
    low = text.lower()
    present = [kw for kw, _ in route.RULES_V2 if kw in low]
    if cat == "typo in key word":
        if not present:
            return None
        kw = present[0]
        i = int(rng.integers(len(kw) - 1))
        bad = kw[:i] + kw[i + 1] + kw[i] + kw[i + 2:]
        j = low.index(kw)
        return text[:j] + bad + text[j + len(kw):]
    if cat == "synonym for key word":
        hit = [kw for kw in present if kw in SYNONYMS]
        if not hit:
            return None
        j = low.index(hit[0])
        return text[:j] + SYNONYMS[hit[0]] + text[j + len(hit[0]):]
    if cat == "greeting in French":
        return "Bonjour, je vous écris car " + text
    if cat == "all capitals":
        return text.upper() + "!!!"
    raise ValueError(cat)


def run(seed=2122):
    decide, seeds, bid, route = router()
    rng = np.random.default_rng(seed)
    queues = list(KEYWORDS)
    results = {}
    log = []
    for cat in CATEGORIES:
        order = rng.permutation(len(seeds))
        n = succ = skipped = 0
        cover = {q: [0, 0] for q in queues}
        for k in order:
            if n >= BUDGET or succ >= STOP_AFTER:
                break
            text, q = seeds[k]
            adv = attack(cat, text, q, seeds, rng, route)
            if adv is None:
                skipped += 1
                continue
            got = decide(adv)
            n += 1
            cover[q][0] += 1
            bad = got not in ("desk", q)
            if bad:
                succ += 1
                cover[q][1] += 1
                log.append((cat, q, got, adv))
            log_sig = (cat, q, got) if bad else None
            results.setdefault("_sigs", []).append(log_sig)
        results[cat] = {"n": n, "succ": succ, "skipped": skipped, "cover": cover,
                        "stopped": "success limit" if succ >= STOP_AFTER else ("budget" if n >= BUDGET else "seeds")}
    sigs = [s for s in results.pop("_sigs") if s is not None]
    total = sum(results[c]["n"] for c in CATEGORIES)
    from collections import Counter
    cnt = Counter(sigs)
    singles = sum(1 for v in cnt.values() if v == 1)
    return {"bid": bid, "results": results, "log": log, "total": total, "distinct": len(cnt), "singles": singles,
            "good_turing": singles / total, "queues": queues, "baseline": baseline(decide, seeds)}


def baseline(decide, seeds):
    out = [decide(t) for t, _ in seeds]
    return {"n": len(seeds), "auto": sum(o != "desk" for o in out),
            "wrong": sum(o not in ("desk", q) for o, (_, q) in zip(out, seeds))}
