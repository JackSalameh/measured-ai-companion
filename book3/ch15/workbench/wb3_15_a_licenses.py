"""WB3.15-a: check the P2 portfolio's declared licenses against the stated use."""
import copy
import license15 as lc

table = lc.load("licenses15.json")["licenses"]
pf = lc.load("portfolio15.json")
rows = lc.check(pf, table)
print(f"Use: {pf['use']['name']} (commercial={pf['use']['commercial']}, distribute={pf['use']['distribute']}, modify={pf['use']['modify']})")
for r in rows:
    print(f"  {r['id']:<4} {r['type']:<6} {r['license']:<17} {r['verdict']}")
    for n in r["notes"]:
        print(f"         - {n}")
s = lc.summary(rows)
print("summary: " + ", ".join(f"{k} {v}" for k, v in s.items()))
# same portfolio, research with no commercial purpose: not commercial, not distributed
pf2 = copy.deepcopy(pf)
pf2["use"] = {"name": "non-commercial research, no product in view, no distribution", "commercial": False,
             "distribute": False, "modify": True}
s2 = lc.summary(lc.check(pf2, table))
pf2b = copy.deepcopy(pf2)
pf2b["use"]["product_research"] = True
s2b = lc.summary(lc.check(pf2b, table))
print("non-commercial research: " + ", ".join(f"{k} {v}" for k, v in s2.items()))
print("research aimed at the product: " + ", ".join(f"{k} {v}" for k, v in s2b.items()))
# after fixes: C2 and C3 replaced by Apache-2.0 and MIT libraries, C7 dropped pending permission,
# C6 owner's terms recorded as CUSTOM
pf3 = copy.deepcopy(pf)
for c in pf3["components"]:
    if c["id"] == "C2":
        c["license"] = "Apache-2.0"
    if c["id"] == "C3":
        c["license"] = "MIT"
    if c["id"] == "C6":
        c["license"] = "CUSTOM"
pf3["components"] = [c for c in pf3["components"] if c["id"] != "C7"]
s3 = lc.summary(lc.check(pf3, table))
print("after fixes: " + ", ".join(f"{k} {v}" for k, v in s3.items()))
