"""A decision table for the EU AI Act (Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744), written for
chapter 14 of Volume III. It classifies a described system and lists the duties that follow for each role, with
every answer traced to an article. It encodes the text as read on 21 December 2026 (ledger L-692, L-693).

This is a teaching tool, not legal advice. It takes the facts it is given as true; deciding those facts (is the
system intended for this purpose? is a third-party conformity assessment required? is there no significant risk?) is the hard part, and the
table makes each one an explicit input so that it can be argued and recorded.
"""
import datetime as dt

D = dt.date
# Application dates, Article 113 as amended (L-693); Article 111(4) for Article 50(2) on older systems.
DATES = {
    "art4": D(2025, 2, 2), "art5": D(2025, 2, 2), "art5_new": D(2026, 12, 2), "gpai": D(2025, 8, 2),
    "general": D(2026, 8, 2), "annex3": D(2027, 12, 2), "annex1": D(2028, 8, 2), "art50_2_old": D(2026, 12, 2),
    "gpai_old": D(2027, 8, 2),
}
PROHIBITED = {  # Article 5(1) points, short labels (book wording)
    "a": "subliminal, manipulative or deceptive techniques causing significant harm",
    "b": "exploiting vulnerabilities due to age, disability or social or economic situation",
    "ba": "generating realistic intimate images of an identifiable person without consent",
    "bb": "generating child sexual abuse material",
    "c": "social scoring leading to detrimental treatment",
    "d": "predicting criminal offences from profiling or personality traits alone",
    "e": "untargeted scraping of facial images to build recognition databases",
    "f": "emotion recognition at the workplace or in education (not for medical or safety reasons)",
    "g": "biometric categorization to infer sensitive characteristics",
    "h": "real-time remote biometric identification in public spaces for law enforcement",
}
ANNEX3 = {
    "1": "biometrics", "2": "critical infrastructure", "3": "education and vocational training",
    "4a": "recruitment or selection", "4b": "decisions on work relationships",
    "5a": "eligibility for, or reclaiming of, public assistance benefits",
    "5b": "creditworthiness or credit score (not fraud detection)", "5c": "life and health insurance pricing",
    "5d": "emergency calls and dispatch", "6": "law enforcement", "7": "migration, asylum and border control",
    "8": "administration of justice and democratic processes",
}
PROVIDER_HR = ["Art 9 risk management system", "Art 10 data governance", "Art 11 technical documentation",
               "Art 12 record-keeping", "Art 13 instructions for deployers", "Art 14 human oversight",
               "Art 15 accuracy, robustness, cybersecurity", "Art 16 provider obligations",
               "Art 17 quality management system", "Art 43 conformity assessment",
               "Art 47 EU declaration of conformity", "Art 48 CE marking", "Art 49(1) registration",
               "Art 72 post-market monitoring", "Art 73 serious incident reporting"]
DEPLOYER_HR = ["Art 26(1) use per the instructions", "Art 26(2) competent human oversight",
               "Art 26(5) monitor operation; suspend and report risks and serious incidents", "Art 26(6) keep logs",
               "Art 26(7) inform workers (employers)", "Art 26(8), 49(3) register the use (public deployers)",
               "Art 26(11) inform the persons decided about (Annex III)"]


def classify(s, on=D(2026, 12, 21)):
    """s: dict of facts. Returns a dict with tier, trace (list of article steps) and duties per role with dates."""
    trace, duties = [], []

    def duty(role, text, start):
        duties.append({"role": role, "duty": text, "applies_from": start.isoformat(), "applies_now": start <= on})

    if s.get("personal_non_professional") and s.get("role") == "deployer":
        trace.append("Art 3(4): personal non-professional use is not deployment; no deployer duties")
        return {"id": s["id"], "tier": "out of scope (deployer)", "trace": trace, "duties": duties}
    for p in s.get("art5", []):
        new = p in ("ba", "bb")
        trace.append(f"Art 5(1)({p}): {PROHIBITED[p]}")
        duty("any", f"prohibited practice, Art 5(1)({p}); fines up to EUR 35 m or 7% (Art 99(3))",
             DATES["art5_new" if new else "art5"])
    tier = "prohibited" if s.get("art5") else None
    if tier is None:
        hr_route = None
        if s.get("annex1_product_or_safety_component"):
            non_safety = s.get("solely_non_safety_use") and not s.get("failure_endangers_safety")
            if non_safety:
                trace.append("Art 6(1a): used solely for non-safety aspects; not a safety component")
            elif s.get("third_party_ca_required") and not s.get("third_party_ca_only_non_safety"):
                hr_route = "annex1_b" if s.get("annex1_section") == "B" else "annex1"
                trace.append("Art 6(1)(a)-(b): safety component of an Annex I product that needs third-party "
                             "conformity assessment" + ("; Art 6(1b): failure endangers health and safety"
                                                         if s.get("failure_endangers_safety") else ""))
                if hr_route == "annex1_b":
                    trace.append("Art 2(2): Annex I Section B legislation; of this Act only Articles 6(1), 60a and "
                                 "102 to 112 apply, the requirements come through the sectoral law")
            else:
                trace.append("Art 6(1)(b), 6(1c): no third-party conformity assessment for health and safety; "
                             "not high-risk by Art 6(1)")
        if s.get("annex3_excluded") == "5b":
            trace.append("Annex III point 5b excludes AI systems used to detect financial fraud; not listed")
        area = s.get("annex3")
        if hr_route is None and area:
            trace.append(f"Art 6(2), Annex III point {area}: {ANNEX3[area]}")
            der = s.get("art6_3")
            if der and not s.get("no_significant_risk"):
                trace.append(f"Art 6(3): condition ({der}) alone does not open the derogation; the provider must "
                             "also show no significant risk of harm")
                der = None
            if der and not s.get("profiling"):
                trace.append(f"Art 6(3)({der}): derogation; provider documents the assessment (Art 6(4)) and "
                             "registers (Art 49(2))")
                duty("provider", "document the Art 6(3) assessment before placing on the market (Art 6(4)); "
                     "register (Art 49(2))", DATES["annex3"])
                tier = "not high-risk (Art 6(3))"
            else:
                if der:
                    trace.append("Art 6(3), third subparagraph: profiling of natural persons, derogation excluded")
                hr_route = "annex3"
        if hr_route == "annex1_b":
            tier = "high-risk (Annex I Section B)"
            duties.append({"role": "provider", "duty": "requirements set through the sectoral legislation (Art 2(2))",
                           "applies_from": None, "applies_now": None})
        elif hr_route:
            tier = "high-risk"
            if s.get("repurposed_by_deployer"):
                trace.append("Art 25(1)(c): the deployer changed the intended purpose so that the system became "
                             "high-risk; it is now the provider (Art 25(2): the first provider no longer is)")
            start = DATES[hr_route]
            a3 = hr_route == "annex3" and area != "2"
            for t in PROVIDER_HR:
                if t.startswith("Art 49(1)") and not a3:
                    continue
                duty("provider", t, start)
            for t in DEPLOYER_HR:
                if t.startswith("Art 26(7)") and not s.get("deployer_is_employer_at_workplace"):
                    continue
                if t.startswith("Art 26(8)") and not (a3 and s.get("deployer_public")):
                    continue
                if t.startswith("Art 26(11)") and not (hr_route == "annex3" and s.get("decides_about_people")):
                    continue
                duty("deployer", t, start)
            if a3 and (s.get("deployer_public") or area in ("5b", "5c")):
                trace.append("Art 27(1): deployer must perform a fundamental rights impact assessment")
                duty("deployer", "Art 27(1) fundamental rights impact assessment before first use", start)
                duty("deployer", "Art 27(3) notify the market surveillance authority of the results", start)
    if tier != "prohibited":
        t50 = []
        if s.get("interacts_with_people") and not s.get("obvious_ai"):
            t50.append(("provider", "Art 50(1) inform people they are interacting with an AI system", DATES["general"]))
        if s.get("generates_synthetic_content") and not s.get("standard_editing_only"):
            start = DATES["art50_2_old"] if s.get("on_market_before_2026_08_02") else DATES["general"]
            t50.append(("provider", "Art 50(2) mark synthetic output machine-readably"
                        + (" (Art 111(4) for systems already on the market)" if s.get("on_market_before_2026_08_02") else ""), start))
        if s.get("emotion_or_biometric_categorisation"):
            t50.append(("deployer", "Art 50(3) inform the persons exposed", DATES["general"]))
        if s.get("deep_fake"):
            t50.append(("deployer", "Art 50(4) disclose a deep fake (image, audio or video)", DATES["general"]))
        if s.get("public_interest_text") and not s.get("editorial_responsibility"):
            t50.append(("deployer", "Art 50(4) disclose generated text published on matters of public interest",
                        DATES["general"]))
        for r, t, d in t50:
            trace.append(f"{t} ({r})")
            duty(r, t, d)
        if tier is None:
            tier = "transparency duties" if t50 else "minimal"
        elif tier == "not high-risk (Art 6(3))" and t50:
            tier += " + transparency"
    if s.get("gpai_model"):
        systemic = s.get("training_flop", 0) > 1e25 or s.get("designated_systemic")
        start = DATES["gpai_old"] if s.get("gpai_before_2025_08_02") else DATES["gpai"]
        trace.append("Art 51(2): presumed systemic risk above 10^25 training FLOP" if systemic
                     else "Art 53: general-purpose AI model")
        tier = ("GPAI model, systemic risk" if systemic else "GPAI model") \
            if tier in (None, "minimal") else tier
        exempt = s.get("open_source_weights_public") and not systemic
        if s.get("open_source_weights_public"):
            trace.append("Art 53(2): open-source exemption from 53(1)(a)-(b) "
                         + ("applies" if exempt else "does not apply to models with systemic risk"))
        for t in ("Art 53(1)(a) technical documentation", "Art 53(1)(b) information for downstream providers",
                  "Art 53(1)(c) copyright policy", "Art 53(1)(d) public summary of training content"):
            if exempt and t.startswith(("Art 53(1)(a)", "Art 53(1)(b)")):
                continue
            duty("provider", t, start)
        if systemic:
            duty("provider", "Art 52(1) notify the Commission within two weeks", start)
            for t in ("Art 55(1)(a) model evaluation", "Art 55(1)(b) assess and mitigate systemic risks",
                      "Art 55(1)(c) serious incident reporting", "Art 55(1)(d) cybersecurity"):
                duty("provider", t, start)
    duty("provider and deployer", "Art 4 AI literacy measures for staff", DATES["art4"])
    trace.append("Art 4: AI literacy applies to all providers and deployers")
    return {"id": s["id"], "tier": tier, "trace": trace, "duties": duties}
