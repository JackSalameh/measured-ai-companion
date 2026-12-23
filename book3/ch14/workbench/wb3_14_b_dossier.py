"""WB3.14-b  Dossier checker (chapter 14, Volume III).

Part 1  Assemble the P1 governance dossier: ten claims, each with evidence files from the book's own Workbenches
        (chapters 10 to 14) and the SHA-256 of each file at assembly; check it.
Part 2  What the checker catches: a compliance claim with no outside attestation, a claim with no evidence, a
        missing file, and an evidence file edited after assembly.
"""
import json
import pathlib
import shutil

import dossier14 as ds

HERE = pathlib.Path(__file__).resolve().parent
B = "books/book3-mastery"
CLAIMS = [
    ("D1", "Under the AI Act as amended in 2026, P1 is not a high-risk AI system; as provider it has the transparency "
           "duties of Art 50(1) and Art 50(2).", [f"{B}/ch14/workbench/expected/wb3_14_a.txt", f"{B}/ch14/workbench/systems14.json"], "own"),
    ("D2", "Every risk in the P1 register has an owner, a treatment and a review date; each mitigated risk links to "
           "existing evidence (test outputs, or a notice text); one item is open with a due date.", [f"{B}/ch14/workbench/p1_register.json", f"{B}/ch14/workbench/expected/wb3_14_a.txt"], "own"),
    ("D3", "A voluntary impact assessment covers the six elements of Art 27(1) and links each impact to the register.",
     [f"{B}/ch14/workbench/p1_impact.json"], "own"),
    ("D4", "Injected instructions and attacks on the plan's slots fail against P1's agent design (0 of 36), and the "
           "security suite runs in CI.", [f"{B}/ch13/workbench/expected/wb3_13_b.txt", f"{B}/ch13/workbench/test_wb3_13.py"], "own"),
    ("D5", "Weights are loaded only from a data-only format pinned by SHA-256, with a provenance record.",
     [f"{B}/ch13/workbench/safeload13.py", f"{B}/ch13/workbench/expected/wb3_13_b.txt"], "own"),
    ("D6", "Refunds wait for a person's approval and carry idempotency keys.", [f"{B}/ch10/workbench/expected/wb3_10_a_graph.txt"], "own"),
    ("D7", "Releases are whole bundles, rolled back as a unit and verified against their manifest.",
     [f"{B}/ch11/workbench/expected/wb3_11_a_release.txt"], "own"),
    ("D8", "Behavior is monitored on P1's own traffic for silent changes.", [f"{B}/ch11/workbench/expected/wb3_11_b_canary.txt"], "own"),
    ("D9", "The P1 assurance case passes its form checks, with evidence digests.",
     [f"{B}/ch12/workbench/expected/case_p1.json", f"{B}/ch12/workbench/expected/wb3_12_b_assurance.txt"], "own"),
    ("D10", "Customers are told that answers are written by an automated assistant and how to reach a person.",
     [f"{B}/ch14/workbench/evidence/p1_ai_disclosure.md"], "own"),
]


def main():
    d = ds.assemble(CLAIMS)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "p1_dossier.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    ev = {e["path"] for c in d["claims"] for e in c["evidence"]}
    errs = ds.check(d)
    print(f"Part 1  P1 governance dossier: {len(d['claims'])} claims, {len(ev)} evidence files, errors {len(errs)}")
    for c in d["claims"]:
        print(f"  {c['id']:4s} {len(c['evidence'])} file(s)  {c['text'][:88]}")
    print("\nPart 2  A broken copy")
    tmp = HERE / "out" / "note_for_dossier.md"
    tmp.write_text("Training data reviewed on 1 December 2026.\n", encoding="utf-8")
    rel = ds.SP.logical(tmp)
    bad = json.loads(json.dumps(d))
    bad["claims"] += ds.assemble([
        ("D11", "P1 complies with ISO/IEC 42001.", [f"{B}/ch14/workbench/p1_register.json"], "own"),
        ("D12", "Training data was reviewed before the last retraining.", [rel], "own")])["claims"]
    bad["claims"].append({"id": "D13", "text": "P1 has no known bias against any customer group.", "evidence": []})
    bad["claims"][9]["evidence"][0]["path"] = f"{B}/ch14/workbench/evidence/p1_notice_v2.md"
    tmp.write_text("Training data reviewed on 1 December 2026; three clusters left unreviewed.\n", encoding="utf-8")
    for e in ds.check(bad):
        print("  " + e)
    att = ds.assemble([("D11", "P1 complies with ISO/IEC 42001.", [f"{B}/ch14/workbench/p1_register.json"], "attestation")])
    print(f"  with a file marked as an outside attestation, D11 passes the checker: errors {len(ds.check(att))} "
          "(the checker sees the label, not whether a certification body issued it)")
    shutil.rmtree(HERE / "out")


if __name__ == "__main__":
    main()
