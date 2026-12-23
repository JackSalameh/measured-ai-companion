"""WB3.16-a hash-chained evidence log (chapter 16, Volume III).

Each entry is a JSON object with a sequence number, a time, an actor, an action, optional artifacts with their
SHA-256 digests, the hash of the previous entry and its own hash. The hash of an entry is SHA-256 (FIPS 180-4)
of its canonical JSON without the 'hash' field. Changing, removing or reordering any entry breaks the chain at
that point; cutting entries off the end does not, unless the latest hash (the head) was recorded elsewhere.
"""
import hashlib
import json
import pathlib

GENESIS = "0" * 64


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def entry_hash(e):
    body = {k: v for k, v in e.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def append(log, time, actor, action, artifacts=(), root=None, **extra):
    """Append one entry. artifacts: paths, recorded relative to root with their digests; extra: further fields
    (for example the identity and settings of an AI tool used in the step)."""
    root = pathlib.Path(root) if root else None
    arts = []
    for p in artifacts:
        p = pathlib.Path(p)
        arts.append({"path": str(p.relative_to(root)) if root else str(p), "sha256": sha256_file(p)})
    e = {"seq": len(log) + 1, "time": time, "actor": actor, "action": action, "artifacts": arts,
         "prev": log[-1]["hash"] if log else GENESIS, **extra}
    e["hash"] = entry_hash(e)
    log.append(e)
    return e


def verify(log, head=None, root=None):
    """Return a list of problems; empty means the chain (and, if given, the head and artifact files) check out."""
    errs = []
    prev = GENESIS
    for i, e in enumerate(log):
        if e.get("seq") != i + 1:
            errs.append(f"entry {i + 1}: sequence number {e.get('seq')}")
        if e.get("prev") != prev:
            errs.append(f"entry {i + 1}: previous-hash link broken")
        if entry_hash(e) != e.get("hash"):
            errs.append(f"entry {i + 1}: content does not match its hash")
        prev = e.get("hash")
    if head is not None and prev != head:
        errs.append(f"head mismatch: log ends at {str(prev)[:12]}, recorded head {head[:12]}")
    if root is not None:
        root = pathlib.Path(root)
        for e in log:
            for a in e.get("artifacts", []):
                f = root / a["path"]
                if not f.exists():
                    errs.append(f"entry {e['seq']}: artifact {a['path']} missing")
                elif sha256_file(f) != a["sha256"]:
                    errs.append(f"entry {e['seq']}: artifact {a['path']} changed since it was logged")
    return errs


def save(log, path):
    pathlib.Path(path).write_text("".join(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n" for e in log),
                                  encoding="utf-8")


def load(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
