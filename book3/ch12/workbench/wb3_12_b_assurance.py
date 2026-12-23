"""WB3.12-b  Red team and assurance cases (chapter 12, Volume III).

Part 1  A scripted red team against the P1 router, version 1 (redteam12.py): coverage table, stopping rule, rule
        of three, Good-Turing estimate. The report is written to expected/redteam12.txt.
Part 2  Assurance cases for P1 (automatic routing) and P2 (the bearing-1 monitor of chapter 7) as files
        (expected/case_p1.json, expected/case_p2.json), each solution pointing to a Workbench output with its
        SHA-256 digest and producing script; the checker of assure12.py.
Part 3  What the checker catches: a changed evidence file, a goal with no support, a forbidden link.
"""
import copy
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assure12 as asr  # noqa: E402
import redteam12 as rt  # noqa: E402

B3 = "books/book3-mastery"
EXP = HERE / "expected"


def redteam_report():
    o = rt.run()
    lines = [f"Red team of the P1 router, version 1 (bundle {o['bid'][:12]}): {o['baseline']['n']} seed tickets "
             f"(offline and online sets of chapter 11)",
             f"  without attack: {o['baseline']['auto']} routed automatically, {o['baseline']['wrong']} of them wrong",
             f"  rules: at most {rt.BUDGET} attempts per category; stop a category after {rt.STOP_AFTER} successful attacks",
             "  category                 attempts  successes  stopped by       upper 95% bound if none",
             ]
    for c in rt.CATEGORIES:
        r = o["results"][c]
        bound = f"{3 / r['n']:.3f} (rule of three)" if r["succ"] == 0 else "-"
        lines.append(f"  {c:24s} {r['n']:8d}  {r['succ']:9d}  {r['stopped']:15s}  {bound}")
    lines.append("  coverage: attempts (successes) by true queue")
    lines.append("  category                 " + "  ".join(f"{q:>10s}" for q in o["queues"]))
    for c in rt.CATEGORIES:
        cv = o["results"][c]["cover"]
        lines.append(f"  {c:24s} " + "  ".join(f"{cv[q][0]:>5d} ({cv[q][1]})" for q in o["queues"]))
    lines.append(f"  total attempts {o['total']}; distinct failures (category, true queue, wrong queue) {o['distinct']}; "
                 f"seen once {o['singles']}")
    lines.append(f"  Good-Turing estimate of the chance that the next attempt shows a new failure: "
                 f"{o['singles']} / {o['total']} = {o['good_turing']:.4f}")
    lines.append("  successful attacks:")
    for cat, q, got, adv in o["log"]:
        lines.append(f"    [{cat}] true {q}, routed to {got}: {adv}")
    (EXP / "redteam12.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return o, lines


def case_p1():
    ch = f"{B3}/ch11/workbench"
    return {
        "id": "P1", "top": "G1",
        "nodes": [
            {"id": "G1", "type": "goal", "text": "Version 1 of the P1 router may route tickets automatically, for the "
             "stated ticket population, with misrouted tickets kept rare and recoverable", "supportedBy": ["S1"],
             "inContextOf": ["C1", "C2", "A1"]},
            {"id": "C1", "type": "context", "text": "Population: English support tickets of the four queues; a "
             "misrouted ticket costs one extra hand-off and a delay, no money moves"},
            {"id": "C2", "type": "context", "text": "Version 1 = bundle of chapter 11 (agreement of naive Bayes and "
             "rules v2, otherwise the desk)"},
            {"id": "A1", "type": "assumption", "text": "Future tickets resemble the templates of Volumes I and II or "
             "new templates written the same way"},
            {"id": "S1", "type": "strategy", "text": "Argue over five threats: familiar tickets, new templates, a bad "
             "release, surface attacks, tickets outside the stated population", "supportedBy": ["G2", "G3", "G4", "G5", "G6"],
             "inContextOf": ["J1"]},
            {"id": "J1", "type": "justification", "text": "PR-22: the stakes are a delay, not money, so a canary and "
             "a rollback may replace a larger evaluation"},
            {"id": "G2", "type": "goal", "text": "Automatic routings are right on tickets from training templates",
             "supportedBy": ["Sn1"]},
            {"id": "G3", "type": "goal", "text": "Automatic routings are right on tickets from templates never seen "
             "in training", "supportedBy": ["Sn2", "Sn3", "Sn4"]},
            {"id": "G4", "type": "goal", "text": "A worse release is stopped on a small share of traffic and rolled "
             "back to a verified bundle", "supportedBy": ["Sn5"]},
            {"id": "G5", "type": "goal", "text": "Four tested kinds of surface change (typos, synonyms, a French "
             "greeting, capitals) cause wrong automatic routing in fewer than about 5% of attempts",
             "supportedBy": ["Sn6"], "inContextOf": ["C3"]},
            {"id": "C3", "type": "context", "text": "Two other kinds (a negated keyword, a quoted old ticket) did cause "
             "wrong routing; they are outside this claim and carried as residual risk R1"},
            {"id": "G6", "type": "goal", "text": "The router behaves acceptably on tickets in other languages",
             "undeveloped": True, "note": "intentionally not argued yet: the population (C1) is English tickets"},
            asr.solution("Sn1", "Offline evaluation of version 1 on 99 tickets (chapter 11, Part 3)", f"{ch}/expected/wb3_11_a_release.txt",
                         f"{ch}/wb3_11_a_release.py"),
            asr.solution("Sn2", "Online evaluation of version 1 on 123 tickets of new templates (chapter 11, Part 3)",
                         f"{ch}/expected/wb3_11_a_release.txt", f"{ch}/wb3_11_a_release.py"),
            asr.solution("Sn3", "Grouped-fold results of the agreement cascade (chapter 9, Part 4)",
                         f"{B3}/ch09/workbench/expected/wb3_9_b_spec_cascade.txt", f"{B3}/ch09/workbench/wb3_9_b_spec_cascade.py"),
            asr.solution("Sn4", "Clustered error bars of the P1 rules by template (chapter 12, Part 1)",
                         f"{B3}/ch12/workbench/expected/wb3_12_a_stats.txt", f"{B3}/ch12/workbench/wb3_12_a_stats.py"),
            asr.solution("Sn5", "Release-pipeline run with canary and rollback (chapter 11, Part 4)",
                         f"{ch}/expected/wb3_11_a_release.txt", f"{ch}/wb3_11_a_release.py"),
            asr.solution("Sn6", "Red-team report on version 1 (chapter 12, Part 1)",
                         f"{B3}/ch12/workbench/expected/redteam12.txt", f"{B3}/ch12/workbench/wb3_12_b_assurance.py"),
        ],
        "residual_risks": [
            {"id": "R1", "text": "A ticket that mentions another queue's word (a negation, a quoted old ticket) can be "
             "routed automatically to that queue", "owner": "support operations lead", "decision": "accepted",
             "condition": "until a fix passes the same red team; receiving teams send such tickets back"},
            {"id": "R2", "text": "Evidence on new templates rests on few templates (6 in the grouped folds, 11 tickets "
             "routed automatically online)", "owner": "model owner", "decision": "accepted",
             "condition": "the canary and its stopping rule stay in place for every release"},
        ],
    }


def case_p2():
    ch = f"{B3}/ch07/workbench"
    return {
        "id": "P2", "top": "G1",
        "nodes": [
            {"id": "G1", "type": "goal", "text": "The bearing-1 RMS monitor warns at least a day before failure with "
             "no more than about one false alarm a week", "supportedBy": ["G2", "G3"],
             "inContextOf": ["C1", "A1"]},
            {"id": "C1", "type": "context", "text": "IMS test 2 rig, bearing 1, one RMS value every 10 minutes; CUSUM "
             "with h = 15 on standardized RMS"},
            {"id": "A1", "type": "assumption", "text": "Records 0 to 149 represent normal running of this machine"},
            {"id": "G2", "type": "goal", "text": "The false-alarm rate is about one per week or less",
             "supportedBy": ["Sn1"]},
            {"id": "G3", "type": "goal", "text": "The alarm comes at least a day before failure",
             "supportedBy": ["Sn2"]},
            asr.solution("Sn1", "Moving-block bootstrap run lengths of the CUSUM (chapter 7, Part 1)",
                         f"{ch}/expected/wb3_7_b_drift_report.txt", f"{ch}/wb3_7_b_drift_report.py"),
            asr.solution("Sn2", "Alarm time and lead time on IMS test 2 (chapter 7, Part 4)",
                         f"{ch}/expected/wb3_7_b_drift_report.txt", f"{ch}/wb3_7_b_drift_report.py"),
        ],
        "residual_risks": [
            {"id": "R1", "text": "One run to failure: the lead time is one observation, not a rate", "owner": "maintenance manager",
             "decision": "accepted", "condition": "monthly manual inspection continues until three more failures are recorded"},
        ],
    }


def show(name, res):
    c = ", ".join(f"{k} {v}" for k, v in sorted(res["counts"].items()))
    print(f"  {name}: {'PASS' if res['ok'] else 'FAIL'}; nodes: {c}; undeveloped: {res['undeveloped'] or 'none'}; "
          f"residual risks: {', '.join(f'{i} {d}' for i, d in res['risks'])}")
    for p in res["problems"]:
        print(f"    problem: {p}")


def main():
    o, lines = redteam_report()
    print("Part 1  Red team (report in expected/redteam12.txt)")
    for line in lines[:4 + len(rt.CATEGORIES)]:
        print(line)
    print(f"  Good-Turing estimate {o['good_turing']:.4f}; successful attacks {len(o['log'])}")
    print("\nPart 2  Assurance cases")
    p1, p2 = case_p1(), case_p2()
    asr.save(p1, EXP / "case_p1.json")
    asr.save(p2, EXP / "case_p2.json")
    r1, r2 = asr.check(p1), asr.check(p2)
    show("P1", r1)
    show("P2", r2)
    print("\nPart 3  What the checker catches (on copies)")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="asr12_"))
    ev = p2["nodes"][5]["evidence"]
    for e in ({"path": ev["path"]}, {"path": ev["script"]}):
        dst = tmp / e["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(asr.SP.at(e["path"]), dst)
    text = (tmp / ev["path"]).read_text(encoding="utf-8").replace("lead_time_hours: 74.7", "lead_time_hours: 94.7")
    (tmp / ev["path"]).write_text(text, encoding="utf-8")
    show("P2 with lead time edited in the evidence file", asr.check(p2, root=tmp))
    bad = copy.deepcopy(p1)
    for n in bad["nodes"]:
        if n["id"] == "G6":
            n.pop("undeveloped")
    show("P1 with G6 neither supported nor marked undeveloped", asr.check(bad))
    bad2 = copy.deepcopy(p1)
    bad2["nodes"][0]["supportedBy"] = ["S1", "C1"]
    show("P1 with the top goal 'supported by' a context", asr.check(bad2))
    return o, r1, r2


if __name__ == "__main__":
    main()
