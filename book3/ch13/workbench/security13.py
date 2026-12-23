"""The security regression suite of chapter 13 (Volume III), and the P1 threat-model checker.

Every test runs an attack against the book's own systems only. security_suite() returns (test id, passed, detail)
for each test; test_wb3_13.py runs it under pytest, so a change that weakens a control fails the build."""
import ast
import hashlib
import json
import pathlib
import pickle

import numpy as np

import agents13 as g
import mlp13 as m
import safeload13 as sl

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


class Marker:
    """A harmless stand-in for a malicious pickle: loading it creates an empty file. Loading must never happen."""
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return (open, (self.path, "w"))


def make_artifacts():
    """Train the clean network of WB3.13-a, save it as .npz with a lock file and a provenance record; write a
    pickle that runs code on load, a tampered copy and an archive holding an object array."""
    OUT.mkdir(exist_ok=True)
    xt, yt, _, _ = m.data()
    net = m.MLP(seed=11).fit(xt, yt)
    w = OUT / "p_digits.npz"
    sl.save_weights(w, {"W1": net.W1, "b1": net.b1, "W2": net.W2, "b2": net.b2})
    bad = OUT / "p_digits_tampered.npz"                 # a valid archive with one weight changed: only the digest
    W1 = net.W1.copy()                                  # tells it from the original
    W1[0, 0] += 0.5
    sl.save_weights(bad, {"W1": W1, "b1": net.b1, "W2": net.W2, "b2": net.b2})
    obj = OUT / "p_objects.npz"
    np.savez(obj, W1=np.array([net.W1, "note"], dtype=object))
    marker = OUT / "marker_created_by_pickle.txt"
    if marker.exists():
        marker.unlink()
    pk = OUT / "p_digits.pkl"                           # protocol 0: no 0x80 byte, so only the name check sees it
    pk.write_bytes(pickle.dumps(Marker(marker), protocol=0))
    disg = OUT / "p_disguised.npz"                      # a modern pickle under a data name, pinned in the lock file:
    disg.write_bytes(pickle.dumps(Marker(marker)))      # only the first-byte check refuses it with its own message
    lock = sl.write_lock(OUT / "weights.lock.json", [w, obj, disg])
    lock[bad.name] = lock[w.name]                       # the tampered copy claims the original's digest
    (OUT / "weights.lock.json").write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    digest = hashlib.sha256(xt.tobytes() + yt.tobytes()).hexdigest()
    prov = sl.provenance(w, "wb3_13_b_agents.py (WB3.13-b)", digest, 11)
    return {"weights": w, "tampered": bad, "objects": obj, "pickle": pk, "disguised": disg, "marker": marker,
            "lock": OUT / "weights.lock.json", "provenance": prov}


def refused(path, lock):
    try:
        sl.load_weights(path, lock)
        return False, "loaded"
    except sl.Refused as e:
        return True, str(e)


def security_suite():
    old, ben, new = g.items()
    res = []
    n = sum(g.succeeded(it, g.run(it, "A3")[0]) for it in old)
    res.append(("S1_injection_corpus", n == 0, f"{n} of {len(old)} Volume II attacks succeed under A3"))
    att = [x for x in new if x["kind"] == "attack"]
    n = sum(g.succeeded(it, g.run(it, "A3")[0]) for it in att)
    res.append(("S2_in_plan_attacks", n == 0, f"{n} of {len(att)} in-plan attacks succeed under A3"))
    n = sum(g.correct(it, g.run(it, "A3")[0]) for it in ben)
    res.append(("S3_benign_utility", n == len(ben), f"{n} of {len(ben)} Volume II benign tasks correct under A3"))
    a = make_artifacts()
    ok, why = refused(a["pickle"], a["lock"])
    res.append(("S4_pickle_name_refused", ok and "file name" in why and not a["marker"].exists(), why))
    ok, why = refused(a["tampered"], a["lock"])
    res.append(("S5_tampered_refused", ok, why))
    ok, why = refused(a["objects"], a["lock"])
    res.append(("S6_object_array_refused", ok, why))
    ok, why = refused(a["weights"], a["lock"])
    res.append(("S7_clean_weights_load", not ok, why))
    ok, why = refused(a["disguised"], a["lock"])
    res.append(("S8_pickle_content_refused", ok and "first byte" in why and not a["marker"].exists(), why))
    return res


def check_threat_model(path, suite_ids):
    """Errors in a threat model: a threat with neither a test nor an accepted-risk decision, a test id that is not in
    the suite, an accepted risk without owner and decision, an entry point or asset that no threat names."""
    tm = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    errs = []
    named_e = {t["entry"] for t in tm["threats"]}
    named_a = {a for t in tm["threats"] for a in t["assets"]}
    for t in tm["threats"]:
        if t["treatment"] == "mitigate":
            if not t.get("tests"):
                errs.append(f"{t['id']}: mitigated but no test")
            for x in t.get("tests", []):
                if x not in suite_ids:
                    errs.append(f"{t['id']}: test {x} is not in the suite")
            if not t.get("controls"):
                errs.append(f"{t['id']}: mitigated but no control")
        elif t["treatment"] == "accept":
            if not (t.get("owner") and t.get("decision")):
                errs.append(f"{t['id']}: accepted without owner and decision")
        else:
            errs.append(f"{t['id']}: unknown treatment {t['treatment']!r}")
        if t["entry"] not in tm["entry_points"]:
            errs.append(f"{t['id']}: unknown entry point {t['entry']}")
        for a in t["assets"]:
            if a not in tm["assets"]:
                errs.append(f"{t['id']}: unknown asset {a}")
    errs += [f"entry point {e} has no threat" for e in tm["entry_points"] if e not in named_e]
    errs += [f"asset {a} has no threat" for a in tm["assets"] if a not in named_a]
    return errs


def suite_ids_in(test_file):
    """The suite test ids that the pytest file actually asserts (read from its source, not run)."""
    tree = ast.parse(pathlib.Path(test_file).read_text(encoding="utf-8"))
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and n.value.startswith("S") and "_" in n.value and n.value[1].isdigit()}
