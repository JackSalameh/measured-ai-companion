"""WB3.11-a  Release manifest and rollback (chapter 11, Volume III).

Part 1  Two bundles of the P1 router: v1 (automatic routing when naive Bayes agrees with the rules) and v2 (a new
        prompt and automatic routing when naive Bayes is at least 0.60 confident). Each is stored with a manifest
        of SHA-256 digests; unchanged parts are stored once.
Part 2  Deploy v1, release v2, roll back to v1: every live file matches v1's manifest and the behavior digest on
        the held-out tickets equals v1's. A partial rollback (model only) leaves a bundle that matches no manifest.
Part 3  Rebuild v1 from its recipe: the same bytes when the build sorts its output; different bytes across
        processes when it does not (Python's string hashing is randomized per process).
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2 = SP.volume(2) / "ch01" / "workbench"
sys.path.insert(0, str(B2))
sys.path.insert(0, str(HERE))
import mlkit as mk  # noqa: E402
import p1_pipeline as p1  # noqa: E402
import wb1_1_a_rules_or_learning as r1  # noqa: E402
import release11 as rel  # noqa: E402
import canary11 as can  # noqa: E402
import numpy as np  # noqa: E402

SEED = 2103
PROMPT_V1 = "Thank you for your message. Your ticket is now with the {queue} team, who will reply within one working day.\n"
PROMPT_V2 = "Thanks for writing in! The {queue} team has your ticket and will get back to you soon.\n"
INDEX = [{"id": "kb-01", "queue": "billing", "text": "Refunds are paid to the original card within ten working days."},
         {"id": "kb-02", "queue": "login", "text": "A password reset link expires after one hour."},
         {"id": "kb-03", "queue": "shipping", "text": "Tracking numbers appear once the courier has scanned the parcel."},
         {"id": "kb-04", "queue": "other", "text": "Our support hours are Monday to Friday, 9:00 to 17:00."}]


def split():
    """Online tickets: one grouped fold (templates never seen in training). The rest is split at random into a
    training set and an offline evaluation set, so the offline set shares the training templates."""
    texts, y, groups = p1.load()
    rest, on = mk.group_kfold(groups, 5, SEED)[0]
    tr_i, off_i = mk.kfold(len(rest), 5, SEED)[0]
    pick = lambda idx: ([texts[i] for i in idx], [str(y[i]) for i in idx])
    return pick(rest[tr_i]), pick(rest[off_i]), pick(on)


def build(train_x, train_y, prompt, cfg):
    model = rel.train_nb(train_x, train_y, p1.QUEUES, 1.0, p1.words)
    return {"model.json": rel.canonical(model),
            "prompt.txt": prompt.encode(),
            "index.json": rel.canonical(INDEX),
            "route.py": rel.ROUTE_TEMPLATE.format(rules=r1.RULES_V2).encode(),
            "config.json": rel.canonical(cfg)}


def score(out, truth):
    auto = [(o, t) for o, t in zip(out, truth) if o["queue"] != "desk"]
    right = sum(o["queue"] == t for o, t in auto)
    return {"n": len(out), "auto": len(auto), "auto_right": right, "auto_wrong": len(auto) - right,
            "auto_share": len(auto) / len(out), "auto_acc": right / len(auto) if auto else float("nan")}


UNSORTED = r'''
import json, sys, hashlib
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import wb3_11_a_release as a, p1_pipeline as p1
(x, y), _, _ = a.split()
vocab = {w for t in x for w in p1.words(t)}                    # a set: iteration order depends on the hash seed
counts = {w: sum(p1.words(t).count(w) for t in x) for w in vocab}
print(hashlib.sha256(json.dumps(counts).encode()).hexdigest()[:12],
      hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest()[:12])
'''


def hash_seed_test():
    res = []
    for s in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=s)
        out = subprocess.run([sys.executable, "-c", UNSORTED, str(HERE), str(B2)], env=env,
                             capture_output=True, text=True, check=True).stdout.split()
        res.append(out)
    return res


def main():
    (tx, ty), (fx, fy), (vx, vy) = split()
    print(f"P1 tickets: {len(tx)} train, {len(fx)} offline evaluation (same templates), "
          f"{len(vx)} online (new templates; grouped fold 0, seed {SEED})")
    root = pathlib.Path(tempfile.mkdtemp(prefix="wb3_11_a_"))
    store, live = rel.Store(root / "store"), root / "live"
    files1 = build(tx, ty, PROMPT_V1, {"rule": "agree", "threshold": None})
    files2 = build(tx, ty, PROMPT_V2, {"rule": "threshold", "threshold": 0.60})
    v1, m1 = store.put(files1)
    v2, m2 = store.put(files2)

    print("\nPart 1  Bundles and manifests")
    for name in rel.PARTS:
        same = "same" if m1["parts"][name] == m2["parts"][name] else "changed"
        print(f"  {name:12s} v1 {m1['parts'][name][:12]}  v2 {m2['parts'][name][:12]}  {same}")
    print(f"  bundle id v1 {v1[:12]}  v2 {v2[:12]}")
    nblob = len(list((root / "store" / "objects").iterdir()))
    print(f"  blobs stored: {nblob} for 10 parts")

    print("\nPart 2  Deploy, release, roll back")
    rel.deploy(store, v1, live)
    out1, d1 = rel.run(live, vx)
    s1 = score(out1, vy)
    rel.deploy(store, v2, live)
    out2, d2 = rel.run(live, vx)
    s2 = score(out2, vy)
    rel.deploy(store, v1, live)
    out3, d3 = rel.run(live, vx)
    mism = rel.verify(store, live)
    for tag, s, d in (("v1", s1, d1), ("v2", s2, d2), ("v1 after rollback", s3 := score(out3, vy), d3)):
        print(f"  {tag:18s} auto {s['auto']}/{s['n']} = {s['auto_share']:.3f}, wrong auto {s['auto_wrong']}, "
              f"auto accuracy {s['auto_acc']:.4f}, behavior digest {d[:12]}")
    print(f"  rollback: mismatched files {len(mism)}; behavior equal to v1: {d3 == d1}")
    # partial rollback: start from v2 live, put back only the model file
    rel.deploy(store, v2, live)
    rel.deploy(store, v1, live, only={"model.json"})
    pm = rel.verify(store, live)
    out4, d4 = rel.run(live, vx)
    s4 = score(out4, vy)
    print(f"  partial rollback (model only): mismatched files {len(pm)} {sorted(pm)}; "
          f"behavior equal to v1: {d4 == d1}; equal to v2: {d4 == d2}; wrong auto {s4['auto_wrong']}")

    print("\nOffline evaluation (same templates) against online tickets (new templates)")
    off = {}
    for tag, bid in (("v1", v1), ("v2", v2)):
        rel.deploy(store, bid, live)
        so = score(rel.run(live, fx)[0], fy)
        off[tag] = so
        print(f"  {tag} offline: auto {so['auto']}/{so['n']} = {so['auto_share']:.3f}, wrong auto {so['auto_wrong']}, "
              f"auto accuracy {so['auto_acc']:.4f}")

    print("\nPart 3  Rebuild from the recipe")
    again = build(tx, ty, PROMPT_V1, {"rule": "agree", "threshold": None})
    v1b, _ = rel.Store(root / "store2").put(again)
    print(f"  rebuilt v1 id {v1b[:12]}; identical: {v1b == v1}")
    hs = hash_seed_test()
    print("  word counts as JSON, three processes (PYTHONHASHSEED 1, 2, 3):")
    for s, (u, srt) in zip("123", hs):
        print(f"    seed {s}: unsorted {u}  sorted {srt}")
    print(f"  distinct unsorted digests {len({h[0] for h in hs})}; distinct sorted digests {len({h[1] for h in hs})}")
    print("\nPart 4  P1 release pipeline: offline gate, canary, automatic rollback")
    p4 = pipeline(store, live, v1, v2, off, vx, vy)
    return {"p4": p4, "off": off, "v1": v1, "v2": v2, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "nblob": nblob, "mism": mism, "pm": pm,
            "d": (d1, d2, d3, d4), "rebuild_same": v1b == v1, "hs": hs}


def pipeline(store, live, base, cand, off, vx, vy, share=0.05, per_day=2000, days=14, tau=0.01, seed=SEED):
    """Offline gate (no wrong automatic routing on the offline set), then a canary on online traffic: each day
    per_day tickets are drawn with replacement from the online tickets, a share goes to the candidate, and a
    misrouted ticket counts when the receiving team sends it back (wrong automatic routing). The one-sided mSPRT
    is checked once a day; on a stop the pipeline rolls back and verifies."""
    gate = off["v2"]["auto_wrong"] == 0
    print(f"  offline gate for the candidate: wrong automatic routings {off['v2']['auto_wrong']} -> pass {gate}")
    wrong = {}
    for tag, bid in (("base", base), ("cand", cand)):
        rel.deploy(store, bid, live)
        out, _ = rel.run(live, vx)
        wrong[tag] = np.array([o["queue"] != "desk" and o["queue"] != t for o, t in zip(out, vy)], dtype=int)
    rel.deploy(store, base, live)
    rng = np.random.default_rng(seed)
    n1 = round(per_day * share)
    n0 = per_day - n1
    x0 = x1 = 0
    log = []
    stop_day = None
    for day in range(1, days + 1):
        x0 += int(wrong["base"][rng.integers(0, len(vx), n0)].sum())
        x1 += int(wrong["cand"][rng.integers(0, len(vx), n1)].sum())
        lr = float(can.msprt_lr(np.array(x0), n0 * day, np.array(x1), n1 * day, tau))
        log.append((day, x0, n0 * day, x1, n1 * day, lr))
        if lr >= 20 and x1 / (n1 * day) > x0 / (n0 * day):
            stop_day = day
            break
    rel.deploy(store, base, live)
    ok = rel.verify(store, live) == []
    _, dig = rel.run(live, vx)
    rel.deploy(store, base, live)
    for day, a, na, b, nb, lr in log:
        print(f"  day {day}: base {a}/{na} sent back, canary {b}/{nb} sent back, mixture likelihood ratio {lr:.3g}")
    print(f"  stop on day {stop_day}; rollback verified against the base manifest: {ok}")
    d1 = log[0]
    lr_wide = float(can.msprt_lr(np.array(d1[1]), d1[2], np.array(d1[3]), d1[4], 0.1))
    print(f"  same day-1 counts with mixing standard deviation 0.1: likelihood ratio {lr_wide:.3g}")
    return {"gate": gate, "log": log, "stop_day": stop_day, "verified": ok, "lr_wide": lr_wide, "rate_base": float(wrong["base"].mean()),
            "rate_cand": float(wrong["cand"].mean())}


if __name__ == "__main__":
    main()
