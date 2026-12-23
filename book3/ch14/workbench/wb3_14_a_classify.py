"""WB3.14-a  Risk register and classifier (chapter 14, Volume III).

Part 1  The AI Act decision table (aiact14.py) on ten systems: P1, P2, P3, variants that change their tier, a
        benefits-recovery system, a workplace emotion camera and a general-purpose model. Every step cites an
        article; duties are listed per role with the date from which each applies, as of 21 December 2026.
Part 2  The P1 risk register and impact assessment, checked (register14.py).
"""
import datetime as dt
import json
import pathlib

import aiact14 as ai
import register14 as rg

HERE = pathlib.Path(__file__).resolve().parent
ON = dt.date(2026, 12, 21)


def main():
    systems = json.loads((HERE / "systems14.json").read_text(encoding="utf-8"))["systems"]
    print(f"Part 1  AI Act classification (text as amended by Regulation (EU) 2026/1744; duties as of {ON})")
    summary = []
    for s in systems:
        r = ai.classify(s, ON)
        now = sum(bool(d["applies_now"]) for d in r["duties"])
        later = sorted({d["applies_from"] or "sectoral law" for d in r["duties"] if not d["applies_now"]})
        summary.append((s["id"], r["tier"], len(r["duties"]), now, later))
        print(f"\n  {s['id']} ({s['role']}): {r['tier']}")
        for t in r["trace"]:
            print(f"    - {t}")
        roles = sorted({d["role"] for d in r["duties"]})
        for role in roles:
            ds = [d for d in r["duties"] if d["role"] == role]
            print(f"    {role}: {len(ds)} duties; " + "; ".join(
                (f"{d['duty'].split(' ', 2)[0]} {d['duty'].split(' ', 2)[1]} from {d['applies_from']}" if d["applies_from"]
                 else d["duty"]) for d in ds[:4])
                + (" ..." if len(ds) > 4 else ""))
    print("\n  Summary")
    print("  system                               tier                           duties  apply now  later dates")
    for i, t, n, now, later in summary:
        print(f"  {i:36s} {t:30s} {n:6d}  {now:9d}  {', '.join(later) if later else '-'}")
    reg, ia = rg.load(HERE / "p1_register.json"), rg.load(HERE / "p1_impact.json")
    print("\nPart 2  P1 risk register (score = likelihood x severity; tolerance for residual score: 8)")
    print("  id   inherent  residual  treatment  owner")
    for rid, sc, res, tr, ow in rg.scores(reg):
        print(f"  {rid:4s} {sc:8d}  {res:8d}  {tr:9s}  {ow}")
    errs = rg.check_register(reg, ON)
    print(f"  register: {len(reg['risks'])} risks, errors {len(errs)}, open items {', '.join(rg.open_items(reg))}")
    ierr = rg.check_impact(ia, reg)
    print(f"  impact assessment: {len(rg.ART27)} sections (Art 27(1)(a)-(f)), {len(ia['specific_risks'])} risks "
          f"linked to the register, errors {len(ierr)}")
    broken = json.loads(json.dumps(reg))
    broken["risks"][1]["owner"] = ""
    broken["risks"][5].pop("decision")
    broken["risks"][2]["residual_likelihood"] = 3
    broken["risks"][7]["review_by"] = "2026-11-30"
    for e in rg.check_register(broken, ON):
        print("  broken copy:", e)


if __name__ == "__main__":
    main()
