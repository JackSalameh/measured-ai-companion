"""Tests for chapter 14 (Volume III)."""
import datetime as dt
import json
import pathlib

import aiact14 as ai
import dossier14 as ds
import register14 as rg

H = pathlib.Path(__file__).resolve().parent
ON = dt.date(2026, 12, 21)


def tiers():
    return {s["id"]: ai.classify(s, ON)["tier"] for s in json.loads((H / "systems14.json").read_text())["systems"]}


def test_tiers():
    t = tiers()
    assert t["P1 helpdesk"] == "transparency duties"
    assert t["P1 used to screen job applicants"] == "high-risk"
    assert t["P2 condition monitoring"] == "minimal" and t["P2 as a protective trip"] == "high-risk (Annex I Section B)"
    assert t["P3 ledger analytics"] == t["P3 used for fraud detection"] == "minimal"
    assert t["P3 used for customer credit limits"] == t["Benefits recovery system"] == "high-risk"
    assert t["Workplace mood camera"] == "prohibited"
    assert t["Open model, 3e25 FLOP"] == "GPAI model, systemic risk"


def test_dates_follow_article_113():
    assert ai.DATES["annex3"] == dt.date(2027, 12, 2) and ai.DATES["annex1"] == dt.date(2028, 8, 2)
    assert ai.DATES["art5_new"] == dt.date(2026, 12, 2) and ai.DATES["art50_2_old"] == dt.date(2026, 12, 2)
    r = ai.classify({"id": "x", "role": "provider", "annex3": "5b"}, ON)
    assert all(not d["applies_now"] for d in r["duties"] if d["duty"].startswith("Art 9"))


def test_derogation_and_profiling():
    a = ai.classify({"id": "a", "role": "provider", "annex3": "4a", "art6_3": "a", "no_significant_risk": True}, ON)
    b = ai.classify({"id": "b", "role": "provider", "annex3": "4a", "art6_3": "a", "no_significant_risk": True,
                     "profiling": True}, ON)
    c = ai.classify({"id": "c", "role": "provider", "annex3": "4a", "art6_3": "a"}, ON)   # condition alone is not enough
    assert a["tier"] == "not high-risk (Art 6(3))" and any("Art 6(4)" in d["duty"] for d in a["duties"])
    assert b["tier"] == c["tier"] == "high-risk"


def test_safety_component_rules():
    base = {"id": "m", "role": "provider", "annex1_product_or_safety_component": True, "third_party_ca_required": True}
    assert ai.classify(dict(base, solely_non_safety_use=True), ON)["tier"] == "minimal"
    assert ai.classify(dict(base, solely_non_safety_use=True, failure_endangers_safety=True), ON)["tier"] == "high-risk"
    assert ai.classify(dict(base, third_party_ca_required=False), ON)["tier"] == "minimal"
    sb = ai.classify(dict(base, failure_endangers_safety=True, annex1_section="B"), ON)
    assert sb["tier"] == "high-risk (Annex I Section B)" and not any(d["duty"].startswith("Art 9") for d in sb["duties"])
    sa = ai.classify(dict(base, failure_endangers_safety=True, annex1_section="A"), ON)
    assert sa["tier"] == "high-risk" and not any(d["duty"].startswith("Art 49") for d in sa["duties"])


def test_article_50_exceptions_and_gpai():
    assert ai.classify({"id": "e", "role": "provider", "generates_synthetic_content": True,
                        "standard_editing_only": True}, ON)["tier"] == "minimal"
    assert ai.classify({"id": "t", "role": "deployer", "public_interest_text": True,
                        "editorial_responsibility": True}, ON)["tier"] == "minimal"
    small = ai.classify({"id": "g", "role": "provider", "gpai_model": True, "open_source_weights_public": True,
                         "training_flop": 1e24}, ON)
    big = ai.classify({"id": "G", "role": "provider", "gpai_model": True, "open_source_weights_public": True,
                       "training_flop": 3e25}, ON)
    assert not any(d["duty"].startswith("Art 53(1)(a)") for d in small["duties"])
    assert any(d["duty"].startswith("Art 53(1)(a)") for d in big["duties"])


def test_fria_only_where_article_27_says():
    pub = ai.classify({"id": "p", "role": "deployer", "annex3": "5a", "deployer_public": True}, ON)
    infra = ai.classify({"id": "i", "role": "deployer", "annex3": "2", "deployer_public": True}, ON)
    priv = ai.classify({"id": "q", "role": "deployer", "annex3": "4a"}, ON)
    has = lambda r: any("Art 27" in d["duty"] for d in r["duties"])
    assert has(pub) and not has(infra) and not has(priv)


def test_register_and_impact():
    reg = rg.load(H / "p1_register.json")
    assert rg.check_register(reg, ON) == [] and rg.open_items(reg) == ["R10"]
    assert rg.check_impact(rg.load(H / "p1_impact.json"), reg) == []
    assert rg.check_register(reg, dt.date(2027, 3, 1))   # dates pass: the register goes stale on its own


def test_dossier():
    d = json.loads((H / "p1_dossier.json").read_text())
    assert ds.check(d) == []
    d["claims"][0]["text"] += " It is fully compliant."
    assert any("compliance claim" in e for e in ds.check(d))
