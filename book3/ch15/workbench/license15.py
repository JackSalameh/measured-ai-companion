"""WB3.15-a license checker: declared licenses of a portfolio against a stated use.

A screening aid, not legal advice. It reads only the declared license identifier;
it does not read the license file, which is the reader's job for every flag it raises.
"""
import json
import pathlib

H = pathlib.Path(__file__).resolve().parent
ORDER = {"ok": 0, "obligation": 1, "review": 2, "conflict": 3}


def load(name):
    return json.loads((H / name).read_text(encoding="utf-8"))


CONTENT = {"attribution", "share-alike", "noncommercial"}   # Creative Commons kinds


def check(portfolio, table):
    """One result per component. 'use' keys: commercial, distribute, modify, and optionally network_service,
    proprietary (the product is shipped closed) and product_research (research aimed at a product)."""
    use, comps = portfolio["use"], {c["id"]: c for c in portfolio["components"]}
    com, dist, mod = use.get("commercial", True), use.get("distribute", True), use.get("modify", True)
    out = []
    for c in portfolio["components"]:
        lic = table.get(c["license"])
        ships = dist and c.get("shipped", True)
        notes = []
        if lic is None:
            notes.append(("review", f"license {c['license']} not in the table"))
        elif lic.get("no_grant"):
            if ships:
                notes.append(("conflict", "no license stated and the component ships: no permission to redistribute"))
            else:
                notes.append(("review", "no license stated: find the owner's terms or ask before relying on it"))
        elif lic.get("review"):
            notes.append(("review", "custom terms: read them against the use"))
        else:
            # Creative Commons duties attach when the material is shared, which includes making it available to
            # the public online; code licenses' notice duties attach on distribution.
            shared = ships or (use.get("network_service") and c.get("shown_to_users", False))
            cc = lic["kind"] in CONTENT
            if com and not lic["commercial"]:
                notes.append(("conflict", "noncommercial license under a commercial use"))
            elif use.get("product_research") and not lic["commercial"]:
                notes.append(("review", "noncommercial license: research aimed at a product may be commercial"))
            if lic["notice"] and (shared if cc else ships):
                notes.append(("obligation", "keep the license and attribution notices"))
            if lic["share_alike"] and mod and shared:
                notes.append(("obligation", "adaptations shared under the same or a compatible license"))
            if lic["use_restrictions"]:
                notes.append(("obligation", "the use restrictions bind this use"
                              + (" and pass to every downstream user" if ships else "")))
            if lic["copyleft"] == "strong" and ships:
                if use.get("proprietary"):
                    notes.append(("conflict", "a closed product cannot ship copyleft code: the combined work "
                                  "would have to be released under this license"))
                else:
                    notes.append(("obligation", "distributed combined work under this license, source offered"))
            if lic.get("network") and use.get("network_service") and (c.get("modified") or c.get("combined_with")):
                notes.append(("obligation", "modified or combined and offered over a network: offer the source to "
                              "remote users (who counts as a user is a question to review)"))
            for o in c.get("combined_with", []):
                oc = comps[o]
                ol = table.get(oc["license"], {})
                if lic["copyleft"] != "strong" or not ships or c["type"] != "code" or oc["type"] != "code":
                    continue
                key = "gpl2" if c["license"].startswith("GPL-2") else "gpl3"
                if key not in ol:
                    notes.append(("review", f"compatibility of {c['license']} with {oc['license']} ({o}) not in the table"))
                elif not ol[key]:
                    notes.append(("conflict", f"{c['license']} cannot be combined with {oc['license']} ({o})"))
        verdict = max((n[0] for n in notes), key=ORDER.get, default="ok")
        out.append({"id": c["id"], "name": c["name"], "type": c["type"], "license": c["license"],
                    "verdict": verdict, "notes": [n[1] for n in notes]})
    return out


def summary(rows):
    s = {k: 0 for k in ORDER}
    for r in rows:
        s[r["verdict"]] += 1
    return s
