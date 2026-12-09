"""WB2.2-a Window explorer.

Part 1 measures five windows (all in the periodic form used for spectral analysis) on a 1,024-point
frame: coherent gain, equivalent noise bandwidth, worst-case scalloping loss, highest side lobe,
main-lobe width (null to null), the leakage 10.5 bins away, and how much it falls by 21.5 bins. Every figure is measured from the window's own
spectrum, computed on a grid 64 times finer than the DFT bins.
Part 2 puts a strong tone between two bins (100.5 Hz) and a tone 60 dB weaker at 120 Hz in one second
of data at 1,000 samples per second, with a little noise. The weak tone counts as visible when adding it
raises the 120 Hz bin by at least 6 dB above what the strong tone leaks there on its own.
Part 3 shows what goes wrong when the symmetric form is used for spectral analysis.
"""
import numpy as np

N, OVER = 1024, 64


def cosine_window(a, n, periodic=True):
    """General cosine window sum_k (-1)^k a_k cos(2 pi k i / m), m = n (periodic) or n - 1 (symmetric)."""
    m = n if periodic else n - 1
    i = np.arange(n)
    return sum(((-1) ** k) * ak * np.cos(2 * np.pi * k * i / m) for k, ak in enumerate(a))


WINDOWS = {
    "rectangular": [1.0],
    "Hann": [0.5, 0.5],
    "Hamming": [0.54, 0.46],
    "Blackman": [0.42, 0.5, 0.08],
    "flat top": [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368],
}


def response_db(w):
    """Window spectrum in dB relative to its DC value, on a grid of N*OVER points (bin = OVER points)."""
    W = np.abs(np.fft.fft(w, len(w) * OVER))
    return 20 * np.log10(np.maximum(W / W[0], 1e-300))


def measure(w):
    n = len(w)
    r = response_db(w)[: n * OVER // 2]
    cg = w.sum() / n
    enbw = n * np.sum(w ** 2) / w.sum() ** 2
    scallop = -r[OVER // 2]
    # the main lobe ends at the first null (below -100 dB); the highest side lobe is the maximum beyond it
    i = int(np.argmax(r < -100))
    first_null = i + int(np.argmin(r[i:i + OVER]))
    width = 2 * first_null / OVER
    side = r[first_null:].max()
    leak10 = r[int(10.5 * OVER)]        # halfway between the nulls at 10 and 11 bins: the side-lobe envelope there
    fall = leak10 - r[int(21.5 * OVER)]  # drop over roughly one doubling of the distance (10.5 to 21.5 bins)
    half = 2 * int(np.argmax(r < 20 * np.log10(0.5))) / OVER   # full width where the gain falls to one half
    return dict(cg=cg, enbw=enbw, scallop=scallop, width=width, side=side, leak10=leak10, fall=fall, half=half)


def part1():
    print("Part 1. Five periodic windows, N = 1024, measured from each window's spectrum")
    print(f"{'window':12s} {'gain':>6s} {'ENBW':>6s} {'scallop':>8s} {'side lobe':>10s} {'main lobe':>10s} {'10.5 bins':>9s} {'fall to 21.5':>12s}")
    print(f"{'':12s} {'':>6s} {'(bins)':>6s} {'(dB)':>8s} {'(dB)':>10s} {'(bins)':>10s} {'(dB)':>9s} {'(dB)':>12s}")
    out = {}
    for name, a in WINDOWS.items():
        m = measure(cosine_window(a, N))
        out[name] = m
        print(f"{name:12s} {m['cg']:6.3f} {m['enbw']:6.2f} {m['scallop']:8.2f} {m['side']:10.1f} {m['width']:10.2f} {m['leak10']:9.1f} {m['fall']:12.1f}")
    print("width at half height (gain 0.5, -6.02 dB), bins: " + ", ".join(f"{k} {v['half']:.2f}" for k, v in out.items()))
    return out


def part2(seed=22):
    fs, n = 1000, 1000
    t = np.arange(n) / fs
    noise = 1e-5 * np.random.default_rng(seed).standard_normal(n)
    strong = np.sin(2 * np.pi * 100.5 * t) + noise
    both = strong + 1e-3 * np.sin(2 * np.pi * 120 * t)
    print(f"\nPart 2. Strong tone at 100.5 Hz, weak tone at 120 Hz (-60 dB), fs = 1000 Hz, N = 1000, noise seed {seed}")
    print(f"{'window':12s} {'120 Hz bin, strong only':>24s} {'with weak tone':>15s} {'rise':>6s} {'visible':>8s}")
    res = {}
    for name, a in WINDOWS.items():
        w = cosine_window(a, n)
        ref = 2 * np.abs(np.fft.rfft(strong * w)).max() / w.sum()
        lev = [20 * np.log10(2 * np.abs(np.fft.rfft(x * w))[120] / w.sum() / ref) for x in (strong, both)]
        rise = lev[1] - lev[0]
        res[name] = (lev[0], lev[1], rise, rise >= 6)
        print(f"{name:12s} {lev[0]:24.1f} {lev[1]:15.1f} {rise:6.1f} {'yes' if rise >= 6 else 'no':>8s}")
    return res


def part3():
    print("\nPart 3. Symmetric versus periodic Hann, N = 16, for a tone exactly on bin 2")
    n = 16
    x = np.cos(2 * np.pi * 2 * np.arange(n) / n)
    for label, per in (("periodic", True), ("symmetric", False)):
        w = cosine_window([0.5, 0.5], n, per)
        A = np.abs(np.fft.fft(x * w))[: n // 2 + 1]
        A = A / A.max()
        nonzero = [k for k in range(n // 2 + 1) if A[k] > 1e-12]
        print(f"{label:10s} bins with energy: {nonzero}  largest outside 1..3: {max([A[k] for k in range(n // 2 + 1) if k not in (1, 2, 3)]):.2e}")


if __name__ == "__main__":
    part1()
    part2()
    part3()
