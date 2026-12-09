"""ex8_kvcache: the key-value cache verified on chapter 7's tiny model (tfkit.TinyLM, seed 701).

1. Scores: for a prompt of 8 tokens followed by 56 forced tokens (seed 8101), the scores at every
   position are computed twice, by the full recomputation of chapter 7 (TinyLM.logits on the whole
   sequence so far) and by the cached step of kvlm.CachedLM. The largest difference is reported;
   the scores are compared, not only the chosen tokens, because the untrained model repeats its input.
2. Size: the cache's bytes after 64 tokens against 2 x layers x tokens x d_model x 8 bytes (float64).
3. Work: multiply-adds of the four projections per generated token, without a cache (all t tokens
   recomputed) and with one (one token), summed over the 64 positions.
4. Time: wall-clock seconds for the 64 positions, both ways (printed for illustration; times differ
   between computers and runs, and the tests ignore them).
"""
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kvlm  # noqa: E402
from kvlm import tf  # noqa: E402

N_PROMPT, N_TOTAL = 8, 64


def main():
    m = tf.TinyLM()
    g = tf.Rng(8101)
    seq = [g.index(m.vocab) for _ in range(N_TOTAL)]
    c = kvlm.CachedLM(m)

    t0 = time.perf_counter()
    full = [m.logits(seq[: t + 1])[-1] for t in range(N_TOTAL)]
    t_full = time.perf_counter() - t0
    t0 = time.perf_counter()
    cached = [c.step(tok) for tok in seq]
    t_cache = time.perf_counter() - t0
    diff = max(float(np.max(np.abs(a - b))) for a, b in zip(full, cached))
    same_top = sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(full, cached))

    L, d = len(m.blocks), m.d
    formula = 2 * L * N_TOTAL * d * 8
    proj_no_cache = sum(4 * (t + 1) * d * d for t in range(N_TOTAL)) * L
    proj_cache = 4 * N_TOTAL * d * d * L

    print("ex8_kvcache  Key-value cache on the tiny model of chapter 7 (seed 701; tokens seed 8101)")
    print(f"1  scores at {N_TOTAL} positions, full recomputation vs cache: largest difference {diff:.1e};"
          f" same top token at {same_top} of {N_TOTAL}")
    print(f"2  cache after {N_TOTAL} tokens: {c.cache_bytes():,} bytes; formula 2 x {L} layers x {N_TOTAL} tokens"
          f" x {d} x 8 bytes = {formula:,}; per token {formula // N_TOTAL:,} bytes")
    print(f"3  projection multiply-adds for {N_TOTAL} positions: without cache {proj_no_cache:,},"
          f" with cache {proj_cache:,} (ratio {proj_no_cache / proj_cache:.1f})")
    print(f"4  wall-clock for {N_TOTAL} positions on this computer: without cache {t_full:.3f} s,"
          f" with cache {t_cache:.3f} s")


if __name__ == "__main__":
    main()
