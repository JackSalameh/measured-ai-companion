"""The fixed arithmetic set of chapter 5 (Volume III): 60 two-step word problems from four templates,
numbers drawn with the series generator (seed 5101). Each problem has an exact integer answer."""
import pathlib
import sys

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

TEMPLATES = [
    ("A shop has {a} boxes with {b} pens in each box. It sells {c} pens. How many pens are left?", lambda a, b, c: a * b - c),
    ("Tom reads {a} pages a day for {b} days, then reads {c} more pages. How many pages does he read in total?", lambda a, b, c: a * b + c),
    ("A bus carries {a} people. At the first stop {b} people get off and {c} people get on. How many people are on the bus now?", lambda a, b, c: a - b + c),
    ("{a} apples are shared equally among {b} children. Each child then eats {c} apples. How many apples does each child have left?", lambda a, b, c: a // b - c),
]


def problems():
    g = Rng(5101)
    out = []
    for i in range(60):
        t = i % 4
        if t == 0:
            a, b = 3 + g.index(10), 6 + g.index(20)
            c = 1 + g.index(a * b - 1)
        elif t == 1:
            a, b, c = 5 + g.index(30), 2 + g.index(9), 1 + g.index(50)
        elif t == 2:
            a = 20 + g.index(40)
            b, c = 1 + g.index(a - 1), 1 + g.index(30)
        else:
            b = 2 + g.index(8)
            q = 3 + g.index(10)
            a, c = b * q, 1 + g.index(q - 1)
        text, f = TEMPLATES[t]
        out.append({"pid": i, "template": t, "text": text.format(a=a, b=b, c=c), "answer": f(a, b, c)})
    return out


if __name__ == "__main__":
    for p in problems()[:8]:
        print(p)
