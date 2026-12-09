"""Chapter 3 example: what a current spectrum can show.

A supply current of 10 A at 50 Hz is amplitude-modulated at a frequency fm by a small relative depth m:
    i(t) = 10 (1 + m cos(2 pi fm t)) sin(2 pi 50 t) + noise,
which by the product-to-sum identity puts two sidebands of amplitude 10 m / 2 at 50 - fm and 50 + fm Hz.
For a mechanical rhythm at the shaft speed (fm = 25 Hz, as in the P2 records) and at the outer-race
defect frequency of chapter 3's bearing at 1,797 rpm (fm = 107.4 Hz, folded to |50 - 107.4| = 57.4 Hz),
the program measures how far the sidebands stand above the noise for three depths m.
One second at 12,000 samples per second, noise standard deviation 0.05 A (as in the P2 records), seed 3302.
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cwru  # noqa: E402

FS, N = 12000, 12000


def current(m, fm, g):
    t = np.arange(N) / FS
    i = 10 * (1 + m * np.cos(2 * np.pi * fm * t)) * np.sin(2 * np.pi * 50 * t)
    return i + np.array([g.normal(0.0, 0.05) for _ in range(N)])


def main():
    g = cwru.mlkit.Rng(3302)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
    print("Current sidebands for a 50 Hz supply modulated at fm (1 s, Hann window, 1 Hz bins)")
    print(f"  {'fm (Hz)':>8s} {'depth m':>8s} {'lines at (Hz)':>16s} {'expected (dB)':>14s} {'measured (dB)':>14s} {'above noise (dB)':>17s}")
    for fm in (25.0, round(cwru.MULT["OR"] * 1797 / 60, 1)):
        for m in (0.06, 0.006, 0.0006):
            x = current(m, fm, g)
            a = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
            lo, hi = abs(50 - fm), 50 + fm
            kl, kh = int(round(lo)), int(round(hi))
            side = (a[kl - 1:kl + 2].max() + a[kh - 1:kh + 2].max()) / 2
            floor = np.median(a[(np.arange(len(a)) > 5) & (np.arange(len(a)) < 400)])
            print(f"  {fm:8.1f} {m:8.4f} {f'{lo:.1f}, {hi:.1f}':>16s} {20 * math.log10(m / 2):14.1f} "
                  f"{20 * math.log10(side / a[50]):14.1f} {20 * math.log10(side / floor):17.1f}")


if __name__ == "__main__":
    main()
