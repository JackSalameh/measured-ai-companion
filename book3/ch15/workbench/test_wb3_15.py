"""Tests for chapter 15 (Volume III)."""
import copy
import datetime as dt

import license15 as lc
import regime15 as rg

T = lc.load("licenses15.json")["licenses"]


def one(lic, use, **c):
    comp = dict({"id": "X", "name": "x", "type": "code", "license": lic}, **c)
    return lc.check({"use": use, "components": [comp]}, T)[0]


SELL = {"commercial": True, "distribute": True, "modify": True}
INTERNAL = {"commercial": False, "distribute": False, "modify": True}


def test_noncommercial_and_no_license():
    assert one("CC-BY-NC-4.0", SELL)["verdict"] == "conflict"
    assert one("CC-BY-NC-4.0", INTERNAL)["verdict"] == "ok"
    assert one("NONE", SELL)["verdict"] == "conflict"
    assert one("NONE", SELL, shipped=False)["verdict"] == "review"


def test_gpl_compatibility_follows_the_fsf_list():
    def pair(a, b):
        pf = {"use": SELL, "components": [{"id": "A", "name": "a", "type": "code", "license": a, "combined_with": ["B"]},
                                          {"id": "B", "name": "b", "type": "code", "license": b, "combined_with": ["A"]}]}
        return [r["verdict"] for r in lc.check(pf, T)]
    assert "conflict" in pair("GPL-2.0-only", "Apache-2.0")
    assert "conflict" not in pair("GPL-3.0-or-later", "Apache-2.0")
    assert "conflict" not in pair("GPL-2.0-only", "MIT")
    pf = {"use": INTERNAL, "components": [{"id": "A", "name": "a", "type": "code", "license": "GPL-2.0-only",
                                           "combined_with": ["B"]},
                                          {"id": "B", "name": "b", "type": "code", "license": "Apache-2.0"}]}
    assert all(r["verdict"] != "conflict" for r in lc.check(pf, T))   # no distribution, no conflict


def test_network_copyleft_needs_modification_and_network_use():
    net = {"commercial": True, "distribute": False, "modify": True, "network_service": True}
    assert one("AGPL-3.0-or-later", net, modified=True)["verdict"] == "obligation"
    assert one("AGPL-3.0-or-later", net, modified=False)["verdict"] == "ok"
    assert one("GPL-3.0-or-later", net, modified=True)["verdict"] == "ok"


def test_use_restrictions_and_share_alike():
    assert "use restrictions" in " ".join(one("OpenRAIL-M", INTERNAL)["notes"])
    assert any("same or a compatible" in n for n in one("CC-BY-SA-4.0", SELL)["notes"])
    assert one("CUSTOM", SELL)["verdict"] == "review"


def test_portfolio_summary():
    pf = lc.load("portfolio15.json")
    assert lc.summary(lc.check(pf, T)) == {"ok": 0, "obligation": 5, "review": 2, "conflict": 3}


def test_review_fixes():
    closed = dict(SELL, proprietary=True)
    assert one("GPL-3.0-or-later", closed)["verdict"] == "conflict"
    pf = {"use": SELL, "components": [
        {"id": "A", "name": "a", "type": "code", "license": "GPL-3.0-or-later", "combined_with": ["B", "C"]},
        {"id": "B", "name": "b", "type": "data", "license": "CC-BY-4.0"},
        {"id": "C", "name": "c", "type": "code", "license": "CUSTOM"}]}
    assert lc.check(pf, T)[0]["verdict"] == "review"          # content is not code; custom code needs review
    net = {"commercial": True, "distribute": False, "modify": True, "network_service": True}
    assert one("CC-BY-SA-4.0", net, shown_to_users=True)["verdict"] == "obligation"
    assert one("CC-BY-SA-4.0", net)["verdict"] == "ok"
    assert one("CC-BY-NC-4.0", dict(INTERNAL, product_research=True))["verdict"] == "review"
    assert one("AGPL-3.0-or-later", net, combined_with=[])["verdict"] == "ok"


def test_regimes():
    d = rg.load()
    assert rg.validate(d) == [] and len(d["rows"]) == 13
    assert rg.stale(d, dt.date(2027, 1, 20)) == [] and len(rg.stale(d, dt.date(2027, 1, 21))) == 13
    bad = copy.deepcopy(d)
    bad["rows"][0]["checked"] = "yesterday"
    assert rg.validate(bad)
