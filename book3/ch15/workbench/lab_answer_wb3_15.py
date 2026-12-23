"""Lab answer, chapter 15 (Volume III): P1 offered as a hosted service, its declared licenses checked."""
import license15 as lc

table = lc.load("licenses15.json")["licenses"]
lab = {"use": {"name": "P1 as a paid hosted service", "commercial": True, "distribute": False, "modify": True,
               "network_service": True},
       "components": [
           {"id": "L1", "name": "P1 graph and tools (own)", "type": "code", "license": "Apache-2.0"},
           {"id": "L2", "name": "search server, patched", "type": "code", "license": "AGPL-3.0-or-later", "modified": True},
           {"id": "L3", "name": "parsing library, unmodified", "type": "code", "license": "GPL-3.0-or-later"},
           {"id": "L4", "name": "customer help-center articles", "type": "data", "license": "CUSTOM"},
           {"id": "L5", "name": "sentence-embedding model", "type": "model", "license": "CC-BY-NC-4.0"},
           {"id": "L6", "name": "public FAQ set used for tests", "type": "data", "license": "CC-BY-4.0"}]}
rows = lc.check(lab, table)
for r in rows:
    print(f"{r['id']} {r['license']}: {r['verdict']}" + "".join(f"\n  - {n}" for n in r["notes"]))
print("summary: " + ", ".join(f"{k} {v}" for k, v in lc.summary(rows).items()))
