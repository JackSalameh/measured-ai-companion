"""WB3.18-b  Design review: the checklist of chapter 18 scored against a sample design."""
import review18 as rv

if __name__ == "__main__":
    print("WB3.18-b  Design review against a 20-item checklist")
    rv.report("Sample design", rv.load("design_checklist.json"), rv.load("sample_design18.json"))
