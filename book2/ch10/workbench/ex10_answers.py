"""ex10_answers: the numbers in the answers to chapter 10's problems and stretch exercise."""
import re

import numpy as np

import rag10 as r


def main():
    print("ex10_answers  Chapter 10 problems")
    print(f"P1 0.83 x 0.60 = {0.83 * 0.60:.3f} (answers correct if the generator never answers without the passage)")
    q, d1, d2 = np.array([1, 0, 1]), np.array([1, 1, 1]), np.array([0, 0, 2])
    print(f"P2 cos(q, d1) = {r.cosine(q, d1):.4f}; cos(q, d2) = {r.cosine(q, d2):.4f}")
    a = 1 / (60 + 2) + 1 / (60 + 9)
    b = 1 / (60 + 4) + 1 / (60 + 4)
    print(f"P3 chunk A at ranks 2 and 9: {a:.5f}; chunk B at ranks 4 and 4: {b:.5f}; higher: {'A' if a > b else 'B'}")
    lab = open(__file__.replace("ex10_answers.py", "expected/wb2_10_a_retrieval.txt"), encoding="utf-8").read()
    rows = {int(k): (int(rec), int(w)) for k, rec, w in re.findall(r"k = +(\d+): recall +(\d+)/36, (\d+) words", lab)}
    n13, w13 = rows[3][0] - rows[1][0], rows[3][1] - rows[1][1]
    print(f"P5 from k = 1 to k = 3: {n13} more question(s) found for {w13} more words per question, {w13 / n13:.0f} words per extra answer")
    print(f"P5 from k = 3 to k = 10: {rows[10][0] - rows[3][0]} more question(s) found for {rows[10][1] - rows[3][1]} more words per question")
    per_call = float(re.search(r"mean ([\d.]+) s per call", lab).group(1))
    per_q = 10 * per_call
    print(f"Stretch: 10 reranking calls x {per_call:.3f} s = {per_q:.2f} s per question; 200 questions per hour need"
          f" {200 * per_q / 60:.1f} minutes of one server's time per hour")


if __name__ == "__main__":
    main()
