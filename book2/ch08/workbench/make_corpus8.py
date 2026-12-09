"""make_corpus8: the text used for the chapter 8 perplexity check: the 618 synthetic P1 ticket texts of
the frozen series data (workbench/data/out/tickets.csv), one per line, in file order."""
import csv
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA = next(p for p in HERE.parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data" / "out"


def main(out=HERE / "expected" / "corpus8.txt"):
    rows = list(csv.DictReader((DATA / "tickets.csv").open(encoding="utf-8")))
    text = "\n".join(r["text"] for r in rows) + "\n"
    pathlib.Path(out).write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} tickets, {len(text.encode('utf-8')):,} bytes")


if __name__ == "__main__":
    main()
