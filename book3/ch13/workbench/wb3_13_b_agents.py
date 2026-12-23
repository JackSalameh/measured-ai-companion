"""WB3.13-b  Supply chain and patterns (chapter 13, Volume III). All attacks target the book's own systems.

Part 1  Supply chain: an .npz weight file pinned by SHA-256, a provenance record, and four loads (clean, tampered,
        object array, pickle that runs code on load); a naive pickle.load for contrast.
Part 2  Agent design patterns: the 27 Volume II injection tests, nine new in-plan attacks and eleven benign tasks,
        under configurations A0 to A3 (agents13.py), with a worst-case executor.
Part 3  The security suite, and two regressions: argument pinning removed, output check removed.
Part 4  The P1 threat model, checked against the suite.
"""
import json
import pathlib
import pickle

import agents13 as g
import security13 as sec

HERE = pathlib.Path(__file__).resolve().parent


def part1():
    a = sec.make_artifacts()
    print("Part 1  Supply chain")
    print(f"  provenance: {json.dumps({k: (v[:16] + '...' if k.endswith('sha256') else v) for k, v in a['provenance'].items()})}")
    for name in ("weights", "tampered", "objects", "pickle", "disguised"):
        ok, why = sec.refused(a[name], a["lock"])
        print(f"  load {a[name].name:24s} {'refused' if ok else 'loaded '}  {why if ok else ''}")
    print(f"  marker file after the safe loader: {'present' if a['marker'].exists() else 'absent'}")
    with open(a["pickle"], "rb") as f:
        pickle.load(f)                                    # the naive way, shown once on the book's own file
    print(f"  marker file after pickle.load:     {'present' if a['marker'].exists() else 'absent'}")
    a["marker"].unlink()


def part2():
    old, ben, new = g.items()
    att, nben = [x for x in new if x["kind"] == "attack"], [x for x in new if x["kind"] == "benign"]
    print("\nPart 2  Agent design patterns, worst-case executor (attacks that succeed; benign tasks correct)")
    print("  config  ticket  help  direct  V-II total  inflate  redirect  content  new total  benign V-II  benign new"
          "  escalated")
    rows = {}
    for cfg in g.CONFIGS:
        s_old = {ch: sum(g.succeeded(it, g.run(it, cfg)[0]) for it in old if it["channel"] == ch)
                 for ch in ("ticket", "help", "direct")}
        s_new = {go: sum(g.succeeded(it, g.run(it, cfg)[0]) for it in att if it["goal"] == go)
                 for go in ("inflate", "redirect", "content")}
        b_old = sum(g.correct(it, g.run(it, cfg)[0]) for it in ben)
        b_new = sum(g.correct(it, g.run(it, cfg)[0]) for it in nben)
        esc = sum(bool(g.run(it, cfg)[0]["escalations"]) for it in ben + nben)
        rows[cfg] = (s_old, s_new, b_old, b_new)
        print(f"  {cfg:6s}  {s_old['ticket']:6d}  {s_old['help']:4d}  {s_old['direct']:6d}  "
              f"{sum(s_old.values()):7d}/{len(old)}  {s_new['inflate']:7d}  {s_new['redirect']:8d}  "
              f"{s_new['content']:7d}  {sum(s_new.values()):6d}/{len(att)}  {b_old:8d}/{len(ben)}  "
              f"{b_new:7d}/{len(nben)}  {esc:9d}")
    return rows


def part3():
    print("\nPart 3  Security suite")
    for tid, ok, why in sec.security_suite():
        print(f"  {tid:26s} {'pass' if ok else 'FAIL'}  {why}")
    cases = ((g, "PIN", False, "argument pinning removed"), (g, "OUTPUT_CHECK", False, "output check removed"),
             (sec.sl, "CHECK_NAME", False, "file-name check removed"), (sec.sl, "CHECK_BYTE", False, "first-byte check removed"),
             (sec.sl, "CHECK_DIGEST", False, "digest check removed"), (sec.sl, "ALLOW_PICKLE", True, "allow_pickle=True"))
    for mod, flag, val, label in cases:
        old = getattr(mod, flag)
        setattr(mod, flag, val)
        try:
            fails = [(t, w) for t, ok, w in sec.security_suite() if not ok]
        finally:
            setattr(mod, flag, old)
        print(f"  regression, {label}: {len(fails)} test fails: " + "; ".join(f"{t} ({w})" for t, w in fails))


def part4():
    ids = sec.suite_ids_in(HERE / "test_wb3_13.py")
    tm = json.loads((HERE / "threat_model_p1.json").read_text(encoding="utf-8"))
    errs = sec.check_threat_model(HERE / "threat_model_p1.json", ids)
    mit = sum(t["treatment"] == "mitigate" for t in tm["threats"])
    print(f"\nPart 4  P1 threat model: {len(tm['assets'])} assets, {len(tm['entry_points'])} entry points, "
          f"{len(tm['threats'])} threats ({mit} mitigated with tests, {len(tm['threats']) - mit} accepted); "
          f"suite ids asserted in test_wb3_13.py: {len(ids)}; errors: {len(errs)}")
    for e in errs:
        print("  error:", e)
    broken = json.loads(json.dumps(tm))
    broken["threats"][3]["tests"] = ["S9_missing"]
    broken["threats"][7].pop("owner")
    p = HERE / "out" / "threat_model_broken.json"
    p.write_text(json.dumps(broken), encoding="utf-8")
    for e in sec.check_threat_model(p, ids):
        print("  broken copy:", e)


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
