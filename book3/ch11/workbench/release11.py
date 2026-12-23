"""Release bundles, manifests, an artifact store, deployment and rollback (chapter 11, Volume III).

A bundle is five files: the model (naive Bayes parameters as JSON), the prompt (the reply template), the retrieval
index (help-center passages), the code (the routing function, as a Python source file) and the configuration. The
manifest lists each file with its SHA-256 digest; the bundle's identifier is the digest of the canonical manifest.
The store keeps every file once, under its digest (content addressing), and every manifest under the bundle's
identifier. Deploying writes the bundle's files into a live folder and a pointer to its identifier; rolling back
deploys an earlier identifier the same way and verifies every file against the manifest.
"""
import hashlib
import importlib.util
import json
import math
import pathlib
import shutil
from collections import Counter

PARTS = ("model.json", "prompt.txt", "index.json", "route.py", "config.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class Store:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        (self.root / "objects").mkdir(parents=True, exist_ok=True)
        (self.root / "releases").mkdir(exist_ok=True)

    def put(self, files):
        """files: name -> bytes. Stores each blob once; returns (bundle id, manifest)."""
        manifest = {"parts": {}}
        for name in PARTS:
            b = files[name]
            d = sha(b)
            p = self.root / "objects" / d
            if not p.exists():
                p.write_bytes(b)
            manifest["parts"][name] = d
        bid = sha(canonical(manifest))
        (self.root / "releases" / f"{bid}.json").write_bytes(canonical(manifest))
        return bid, manifest

    def manifest(self, bid):
        return json.loads((self.root / "releases" / f"{bid}.json").read_text())

    def blob(self, digest):
        b = (self.root / "objects" / digest).read_bytes()
        assert sha(b) == digest, "store corrupted"
        return b


def deploy(store, bid, live, only=None):
    """Write the bundle's files into the live folder (all parts, or only the named ones) and point at it."""
    live = pathlib.Path(live)
    live.mkdir(parents=True, exist_ok=True)
    m = store.manifest(bid)
    for name, d in m["parts"].items():
        if only is None or name in only:
            (live / name).write_bytes(store.blob(d))
    (live / "CURRENT").write_text(bid)


def verify(store, live):
    """Does every live file match the manifest of the bundle the pointer names? Returns the list of mismatches."""
    live = pathlib.Path(live)
    m = store.manifest((live / "CURRENT").read_text())
    return [n for n, d in m["parts"].items() if sha((live / n).read_bytes()) != d]


def load_route(live):
    spec = importlib.util.spec_from_file_location(f"route_{abs(hash(str(live)))}", pathlib.Path(live) / "route.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(live, tickets):
    """Behavior of the live bundle on a fixed list of tickets: one decision per ticket, and the digest of all."""
    live = pathlib.Path(live)
    model = json.loads((live / "model.json").read_text())
    cfg = json.loads((live / "config.json").read_text())
    template = (live / "prompt.txt").read_text()
    index = json.loads((live / "index.json").read_text())
    route = load_route(live)
    out = [route.decide(t, model, cfg, template, index) for t in tickets]
    return out, sha(canonical(out))


# ------------------------------------------------------------------ building the parts
def train_nb(texts, labels, queues, alpha, words):
    vocab = sorted({w for t in texts for w in words(t)})
    prior, like = {}, {}
    for q in queues:
        docs = [t for t, l in zip(texts, labels) if l == q]
        c = Counter(w for t in docs for w in words(t))
        total = sum(c.values()) + alpha * len(vocab)
        prior[q] = math.log((len(docs) + 1) / (len(texts) + len(queues)))
        like[q] = {w: math.log((c[w] + alpha) / total) for w in vocab}
    return {"queues": list(queues), "alpha": alpha, "prior": prior, "like": like}


ROUTE_TEMPLATE = '''"""Routing code of the P1 bundle: naive Bayes, Volume I's rules v2, and an automatic-routing rule from config."""
import math

RULES_V2 = {rules!r}


def words(t):
    return [w.strip("?.,!").lower() for w in t.split()]


def rules(text):
    t = text.lower()
    for keyword, label in RULES_V2:
        if keyword in t:
            return label
    return "other"


def nb(text, model):
    q0 = model["queues"][0]
    ws = [w for w in words(text) if w in model["like"][q0]]
    s = [model["prior"][q] + sum(model["like"][q][w] for w in ws) for q in model["queues"]]
    m = max(s)
    e = [math.exp(x - m) for x in s]
    z = sum(e)
    p = [x / z for x in e]
    i = max(range(len(p)), key=lambda j: (p[j], -j))
    return model["queues"][i], p[i]


def decide(text, model, cfg, template, index):
    q, conf = nb(text, model)
    auto = q == rules(text) if cfg["rule"] == "agree" else conf >= cfg["threshold"]
    return {{"queue": q if auto else "desk", "nb": q, "reply": template.format(queue=q) if auto else ""}}
'''
