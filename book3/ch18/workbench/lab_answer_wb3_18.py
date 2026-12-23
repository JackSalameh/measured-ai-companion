"""Lab answer, chapter 18 (Volume III): the design review applied to the reader's own P1 as the book built it.
The risks are read from chapter 14's register at review time, so the review sees the register as it is."""
import json
import pathlib

import review18 as rv

H = pathlib.Path(__file__).resolve().parent
REGISTER = H.parents[1] / "ch14" / "workbench" / "p1_register.json"

if __name__ == "__main__":
    design = rv.load("p1_design18.json")
    design["governance"]["risks"] = json.loads(REGISTER.read_text(encoding="utf-8"))["risks"]
    print(f"(risks read from chapter 14's register: {len(design['governance']['risks'])})")
    rv.report("Own-portfolio review", rv.load("design_checklist.json"), design)
