"""Answer to the chapter 14 lab (Volume III): four new systems through the decision table."""
import datetime as dt

import aiact14 as ai

LAB = [
    {"id": "University admission ranking", "role": "deployer", "annex3": "3", "profiling": True, "deployer_public": True,
     "decides_about_people": True},
    {"id": "CV format converter for a recruiter", "role": "provider", "annex3": "4a", "art6_3": "a",
     "no_significant_risk": True},
    {"id": "Marketing video generator", "role": "deployer", "generates_synthetic_content": True, "deep_fake": True},
    {"id": "Life-insurance pricing model", "role": "deployer", "annex3": "5c", "profiling": True,
     "decides_about_people": True},
]


def main():
    for s in LAB:
        r = ai.classify(s, dt.date(2026, 12, 21))
        print(f"{s['id']}: {r['tier']}")
        for t in r["trace"]:
            print(f"  - {t}")
        ds = [d["applies_from"] for d in r["duties"] if d["applies_from"]]
        print(f"  duties: {len(r['duties'])}; first applies {min(ds)}, last {max(ds)}")


if __name__ == "__main__":
    main()
