"""Download the 48 CWRU files used in chapters 3 to 5 from the Bearing Data Center and check them.

    python get_cwru.py [folder]        (default: ./cwru_data; then set MEASUREDAI_CWRU to that folder)

The files come from https://engineering.case.edu/sites/default/files/<number>.mat (about 148 MB in all).
Each file's size and SHA-256 are compared with cwru_manifest.txt, the values of the files as downloaded
for this book on 2 December 2026. A mismatch means the Center changed a file: the book's numbers may then
differ from yours. The data belong to Case Western Reserve University; this repository does not copy them.
"""
import hashlib
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).parent
URL = "https://engineering.case.edu/sites/default/files/{}.mat"


def main(folder):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bad = 0
    for line in (HERE / "cwru_manifest.txt").read_text().splitlines():
        name, size, sha = line.split()
        p = folder / f"{name}.mat"
        if not p.exists():
            print(f"downloading {name}.mat")
            urllib.request.urlretrieve(URL.format(name), p)
        data = p.read_bytes()
        ok = len(data) == int(size) and hashlib.sha256(data).hexdigest() == sha
        bad += not ok
        print(f"{name:>5s}.mat {len(data):>10d} bytes  {'ok' if ok else 'DIFFERS FROM THE BOOK'}")
    print("all files match the manifest" if bad == 0 else f"{bad} files differ from the manifest")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "cwru_data")
