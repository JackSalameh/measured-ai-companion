"""A defensive model loader for chapter 13 (Volume III): weights travel as .npz arrays (no pickle), every file is
pinned by SHA-256 in a lock file, and each artifact carries a provenance record.

Refusals, in order, each a separate layer: a file name that marks a pickle format; a first byte that marks a modern
pickle (protocol 2 or later starts with 0x80); a file missing from the lock file; a digest that differs from the lock
file; and, inside numpy.load with allow_pickle=False, any pickled content such as an object array (ValueError) or
an archive that does not unpack (BadZipFile)."""
import hashlib
import json
import pathlib
import zipfile

import numpy as np

CHECK_NAME = CHECK_BYTE = CHECK_DIGEST = True      # one switch per layer; the workbench turns each off once
ALLOW_PICKLE = False
PICKLE_SUFFIXES = {".pkl", ".pickle", ".pt", ".pth", ".bin", ".joblib"}


class Refused(Exception):
    pass


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def save_weights(path, arrays):
    np.savez(path, **arrays)


def write_lock(lockfile, paths):
    lock = {pathlib.Path(p).name: sha256(p) for p in paths}
    pathlib.Path(lockfile).write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def provenance(path, produced_by, data_digest, seed):
    return {"artifact": pathlib.Path(path).name, "sha256": sha256(path), "format": "npz arrays, no pickle",
            "produced_by": produced_by, "training_data_sha256": data_digest, "seed": seed}


def load_weights(path, lockfile):
    path = pathlib.Path(path)
    if CHECK_NAME and path.suffix.lower() in PICKLE_SUFFIXES:
        raise Refused(f"{path.name}: pickle file name refused (loading it could run code)")
    if CHECK_BYTE and path.read_bytes()[:1] == b"\x80":
        raise Refused(f"{path.name}: pickle content refused (first byte 0x80)")
    lock = json.loads(pathlib.Path(lockfile).read_text(encoding="utf-8"))
    if path.name not in lock:
        raise Refused(f"{path.name}: not in the lock file")
    if CHECK_DIGEST and sha256(path) != lock[path.name]:
        raise Refused(f"{path.name}: SHA-256 differs from the lock file")
    try:
        with np.load(path, allow_pickle=ALLOW_PICKLE) as z:
            return {k: z[k] for k in z.files}
    except (ValueError, zipfile.BadZipFile) as e:
        raise Refused(f"{path.name}: {e}") from None
