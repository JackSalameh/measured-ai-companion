"""Where the three volumes are. The book's own repository keeps them in books/book1-foundations, books/book2-systems
and books/book3-mastery; the companion repository readers download keeps them in book1, book2 and book3. Programs
name files by their path in the book's repository (the "logical" path, which is also what they print), and this
module finds the file in whichever layout is present."""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
NAMES = {1: "book1-foundations", 2: "book2-systems", 3: "book3-mastery"}
ROOT = next(q for q in HERE.parents if (q / "books" / NAMES[3]).is_dir() or (q / "book3").is_dir())
COMPANION = not (ROOT / "books" / NAMES[3]).is_dir()


def volume(n):
    """The folder of volume n."""
    return ROOT / (f"book{n}" if COMPANION else f"books/{NAMES[n]}")


def at(rel):
    """The file named by a logical path such as 'books/book3-mastery/ch14/workbench/p1_register.json'."""
    rel = str(rel).replace("\\", "/")
    if COMPANION:
        for n, name in NAMES.items():
            if rel.startswith(f"books/{name}/"):
                rel = f"book{n}/" + rel[len(f"books/{name}/"):]
    return ROOT / rel


def logical(path):
    """The logical path of a file inside the repository, whatever the layout."""
    rel = pathlib.Path(path).resolve().relative_to(ROOT).as_posix()
    if COMPANION:
        for n, name in NAMES.items():
            if rel.startswith(f"book{n}/"):
                rel = f"books/{name}/" + rel[len(f"book{n}/"):]
    return rel
