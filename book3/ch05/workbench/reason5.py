"""Shared parsing for the recorded runs of chapter 5: final-answer extraction and the step verifier."""
import re

UNITS = r"(?:\s+(?:\\text\{[^}]*\}|[A-Za-z/]+\.?)){0,4}"   # bounded, one unit per space: no catastrophic backtracking
EQ = re.compile(r"(-?\d+)" + UNITS + r"\s*([-+*/×÷]|\\times|\\div)\s*(-?\d+)" + UNITS + r"\s*=\s*(-?\d+)")
ANS = re.compile(r"Answer\W{0,4}\s*(-?\d[\d,]*)", re.I)


def answer(text):
    """The number after the last 'Answer:'; None if the trace has no such line."""
    m = ANS.findall(text)
    return int(m[-1].replace(",", "")) if m else None


def equations(text):
    return [(int(a), op, int(b), int(c)) for a, op, b, c in EQ.findall(text)]


def evaluate(a, op, b):
    if op in ("+",):
        return a + b
    if op in ("-",):
        return a - b
    if op in ("*", "×", "\\times"):
        return a * b
    if b == 0:
        return None
    return a / b


def verify(text):
    """Step verifier: it never sees the true answer. It accepts a trace when it has a final answer, at least one
    calculation written as 'x op y = z', every such calculation is arithmetically right, and the final answer
    equals the result of the last calculation."""
    ans = answer(text)
    eqs = equations(text)
    if ans is None or not eqs:
        return False
    for a, op, b, c in eqs:
        v = evaluate(a, op, b)
        if v is None or v != c:
            return False
    return eqs[-1][3] == ans
