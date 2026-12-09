"""WB2.3-a Defect frequencies and envelope.

Part 1: the four defect frequencies of the drive-end bearing (6205-2RS JEM SKF) from its geometry, compared
        with the multiples listed by the CWRU Data Center; the number of balls is recovered from the list.
Part 2: a synthetic inner-race defect: impacts at BPFI ring a 3,200 Hz resonance, their strength rises and
        falls once per shaft turn as the defect passes the load zone, plus shaft vibration and noise
        (noise from the series generator Rng, seed 3301). The raw spectrum and the envelope spectrum
        are compared at the defect frequency.
Part 3: the envelope spectrum of every CWRU fault record (whole record, band chosen by kurtosis): is its
        largest peak between 10 and 400 Hz within 2 Hz of the expected defect frequency or its harmonic?
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cwru  # noqa: E402

FS = cwru.FS


def part1(n_balls=9, angle=0.0):
    d, D = cwru.GEOM["d"], cwru.GEOM["D"]
    r = d / D * math.cos(angle)
    ftf = 0.5 * (1 - r)
    bpfo = n_balls * ftf
    bpfi = n_balls * (1 - ftf)
    bsf = D / (2 * d) * (1 - r * r)
    print("Part 1. Drive-end bearing 6205-2RS JEM SKF: ball 0.3126 in, pitch 1.537 in, contact angle 0")
    print(f"  ratio of listed BPFO to listed FTF: {cwru.MULT['OR'] / cwru.MULT['FTF']:.4f}  -> number of balls {n_balls}")
    print(f"  {'frequency':10s} {'formula':>9s} {'listed':>9s}   (multiples of the shaft speed)")
    for name, val, listed in (("FTF", ftf, cwru.MULT["FTF"]), ("BPFO", bpfo, cwru.MULT["OR"]), ("BPFI", bpfi, cwru.MULT["IR"]),
                              ("BSF", bsf, None), ("2 x BSF", 2 * bsf, cwru.MULT["B"])):
        print(f"  {name:10s} {val:9.4f} {('' if listed is None else f'{listed:9.4f}'):>9s}")
    fr = 1797 / 60
    print(f"  at 1,797 rpm (shaft {fr:.2f} Hz): BPFI {bpfi * fr:.1f} Hz, BPFO {bpfo * fr:.1f} Hz, 2 x BSF {2 * bsf * fr:.1f} Hz, FTF {ftf * fr:.2f} Hz")
    return dict(ftf=ftf, bpfo=bpfo, bpfi=bpfi, bsf=bsf)


def synthetic(seed=3301, seconds=2.0):
    """Inner-race defect: impacts at BPFI exciting a 3,200 Hz resonance (decay 800 per second), impact
    strength 1 + 0.5 cos(2 pi fr t) as the defect turns through the load zone, shaft at fr and 2 fr,
    white noise of standard deviation 0.5."""
    g = cwru.mlkit.Rng(seed)
    fr = 1797 / 60
    bpfi = cwru.MULT["IR"] * fr
    n = int(seconds * FS)
    t = np.arange(n) / FS
    x = np.sin(2 * np.pi * fr * t) + 0.5 * np.sin(2 * np.pi * 2 * fr * t)
    for k in range(int(seconds * bpfi) + 1):
        t0 = k / bpfi
        i0 = int(math.ceil(t0 * FS))
        tau = t[i0:i0 + 600] - t0
        x[i0:i0 + 600] += (1 + 0.5 * math.cos(2 * math.pi * fr * t0)) * np.exp(-800 * tau) * np.sin(2 * np.pi * 3200 * tau)
    x += np.array([g.normal(0.0, 0.5) for _ in range(n)])
    return x, fr, bpfi


def part2():
    x, fr, bpfi = synthetic()
    n = len(x)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    raw = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    f = np.fft.rfftfreq(n, 1 / FS)
    fe, env, band = cwru.envelope_spectrum(x)
    k = int(round(bpfi * n / FS))
    def snr(a, freqs):
        floor = np.median(a[(freqs > 10) & (freqs < 500)])
        return 20 * math.log10(a[k - 1:k + 2].max() / floor)
    sel = (fe > 10) & (fe < 400)
    print(f"\nPart 2. Synthetic inner-race defect, BPFI {bpfi:.1f} Hz, shaft {fr:.2f} Hz, 2 s, noise seed 3301")
    print(f"  band chosen by kurtosis: {band[0]} to {band[1]} Hz")
    print(f"  raw spectrum at BPFI: {snr(raw, f):5.1f} dB above the median level between 10 and 500 Hz")
    print(f"  envelope spectrum at BPFI: {snr(env, fe):5.1f} dB above the same median")
    idx = np.flatnonzero(sel)
    local = [i for i in idx if env[i] > env[i - 1] and env[i] >= env[i + 1]]
    peaks = sorted(fe[sorted(local, key=lambda i: env[i])[-4:]])
    print(f"  four largest envelope peaks (local maxima) between 10 and 400 Hz: {', '.join(f'{p:.1f}' for p in peaks)} Hz"
          f"  (BPFI - fr = {bpfi - fr:.1f}, BPFI + fr = {bpfi + fr:.1f}, 2 x BPFI = {2 * bpfi:.1f})")


def part3(tol=2.0):
    print("\nPart 3. CWRU fault records: largest envelope peak (10-400 Hz) at the expected frequency?")
    print(f"  match = within {tol:.0f} Hz of the defect frequency or of twice it")
    rows, dist_ok, dist_bad = {}, [], []
    for f, loc, dia, load in cwru.CATALOGUE:
        if loc == "N":
            continue
        x, fr = cwru.load(f)
        fe, env, band = cwru.envelope_spectrum(x)
        sel = (fe > 10) & (fe < 400)
        pk = fe[sel][np.argmax(env[sel])]
        target = cwru.MULT[loc] * fr
        dist = min(abs(pk - target), abs(pk - 2 * target))
        ok = dist <= tol
        (dist_ok if ok else dist_bad).append(dist)
        rows.setdefault((loc, dia), []).append(ok)
    print(f"  {'location':9s} " + " ".join(f"{d:>9d}" for d in (7, 14, 21, 28)) + "   (fault diameter, mils; matches out of 4 loads)")
    for loc, name in (("IR", "inner"), ("B", "ball"), ("OR", "outer @6")):
        cells = [f"{sum(rows[(loc, d)])} of 4" if (loc, d) in rows else "no data" for d in (7, 14, 21, 28)]
        print(f"  {name:9s} " + " ".join(f"{c:>9s}" for c in cells))
    tot = {loc: sum(sum(v) for (l, _), v in rows.items() if l == loc) for loc in ("IR", "B", "OR")}
    cnt = {loc: sum(len(v) for (l, _), v in rows.items() if l == loc) for loc in ("IR", "B", "OR")}
    print("  totals: " + ", ".join(f"{k} {tot[k]} of {cnt[k]}" for k in ("IR", "B", "OR")))
    print(f"  matches lie {min(dist_ok):.2f} to {max(dist_ok):.2f} Hz from the target; the nearest non-match {min(dist_bad):.2f} Hz,"
          f" so any tolerance from {max(dist_ok):.1f} to {min(dist_bad):.1f} Hz gives the same table")
    return rows


if __name__ == "__main__":
    part1()
    part2()
    part3()
