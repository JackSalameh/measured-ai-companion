"""WB3.15-b: the dated regime table from regimes15.json, validated, with the staleness check."""
import collections
import copy
import datetime as dt

import regime15 as rg

data = rg.load()
print(f"rows {len(data['rows'])}, errors {len(rg.validate(data))}")
kinds = collections.Counter(r["kind"] for r in data["rows"])
print("kinds: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
print("binding: " + str(sum(r["kind"].startswith("binding") for r in data["rows"])))
for on in (dt.date(2026, 12, 21), dt.date(2027, 1, 20), dt.date(2027, 1, 21), dt.date(2027, 3, 1)):
    print(f"check on {on}: stale rows {len(rg.stale(data, on))}")
bad = copy.deepcopy(data)
bad["rows"][3]["checked"] = "21 Dec 2026"
bad["rows"][5].pop("ledger")
print("broken copy: " + "; ".join(rg.validate(bad)))
print()
print(rg.table(data))
