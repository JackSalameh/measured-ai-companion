"""WB2.2-b Filter and feature pipeline (Python side; the MATLAB side is wb2_2_b_pipeline.m).

Section A: averaged spectra of a healthy record (R001) and a faulty one (R004); a zero-phase Butterworth
           band-pass, 2 to 4 kHz, and the band RMS of each.
Section B: the time-frequency trade-off. Band energy (2 to 4 kHz) frame by frame in R004 for four frame
           lengths, and how deeply it rises and falls with the bursts.
Section C: decimation from 12,000 to 2,400 samples per second, with and without an anti-aliasing filter.
Section D: features for all 120 records, the three records logged in g, and the current sidebands.
Section E: zero-phase against one-pass filtering: delay of the burst envelope.
"""
import sys
import pathlib

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sig  # noqa: E402

FS = sig.FS
BAND = (2000.0, 4000.0)
G_RECORDS = (17, 58, 101)          # record indices logged in g in the series file (R018, R059, R102)
SOS = ss.butter(4, BAND, btype="bandpass", fs=FS, output="sos")


def band_power(x, fs, lo, hi, nseg):
    f, p = sig.averaged_psd(x, fs, nseg=nseg)
    s = (f >= lo) & (f <= hi)
    return float(np.sum(p[s]) * (f[1] - f[0]))


def section_a(vh, vf):
    print("Section A. Spectra and the 2-4 kHz band-pass (Butterworth design order 4, so 8 poles; zero-phase)")
    for name, v in (("R001 healthy", vh), ("R004 faulty", vf)):
        y = ss.sosfiltfilt(SOS, v)
        print(f"  {name}: total RMS {np.sqrt(np.mean(v ** 2)):.3f} m/s^2, band RMS {np.sqrt(np.mean(y ** 2)):.3f} m/s^2")
    for nseg in (256, 2048):
        f, p = sig.averaged_psd(vf, FS, nseg=nseg)
        idx = np.where((f > 2700) & (f < 3300))[0]
        top = p[idx].max()
        pk = [f[i] for i in idx if p[i] > p[i - 1] and p[i] > p[i + 1] and p[i] > top / 10]
        sp = np.diff(pk)
        print(f"  R004, {nseg}-sample segments ({FS / nseg:.2f} Hz bins): peaks near 3 kHz at "
              f"{', '.join(f'{v:.0f}' for v in pk)} Hz" + (f"; spacing {sp.mean():.1f} Hz" if len(sp) else ""))


def section_b(vf, hop=16):
    print("\nSection B. Band energy frame by frame in R004 (Hann frames, hop 16 samples)")
    print(f"  {'frame':>6s} {'duration':>9s} {'bin':>8s} {'depth':>6s} {'strongest rhythm':>17s}")
    res = {}
    for nseg in (64, 128, 256, 2048):
        w = sig.hann(nseg)
        f = np.fft.rfftfreq(nseg, 1 / FS)
        band = (f >= BAND[0]) & (f <= BAND[1])
        e = np.array([np.sum(np.abs(np.fft.rfft(vf[s:s + nseg] * w)[band]) ** 2) for s in range(0, FS - nseg + 1, hop)])
        depth = (e.max() - e.min()) / (e.max() + e.min())
        E = np.abs(np.fft.rfft(e - e.mean()))
        fe = np.fft.rfftfreq(len(e), hop / FS)
        rhythm = fe[1 + np.argmax(E[1:])]
        res[nseg] = (depth, rhythm)
        print(f"  {nseg:6d} {1000 * nseg / FS:7.1f} ms {FS / nseg:6.1f} Hz {depth:6.2f} {rhythm:13.1f} Hz")
    return res


def section_c(vh, vf):
    print("\nSection C. Decimation by 5 (12,000 to 2,400 samples per second); power between 450 and 750 Hz")
    print(f"  {'record':14s} {'before':>9s} {'every 5th sample':>17s} {'decimate (filter first)':>24s}")
    for name, v in (("R001 healthy", vh), ("R004 faulty", vf)):
        before = band_power(v, FS, 450, 750, 1024)
        naive = band_power(v[::5], FS / 5, 450, 750, 256)
        good = band_power(ss.decimate(v, 5), FS / 5, 450, 750, 256)
        print(f"  {name:14s} {before:9.4f} {naive:17.4f} {good:24.4f}")
    print(f"  the 3,000 Hz resonance folds to |3000 - 2400| = {abs(3000 - 2400)} Hz in the new band (Nyquist {FS / 10:.0f} Hz)")


def features(v, c):
    f, p = sig.averaged_psd(v, FS, nseg=1024)
    p, f = p[1:], f[1:]                                   # drop DC
    band = (f >= BAND[0]) & (f <= BAND[1])
    df = f[1] - f[0]
    out = {
        "band_ms": float(np.sum(p[band]) * df),          # mean square in the band (units^2)
        "band_frac": float(np.sum(p[band]) / np.sum(p)),
        "centroid": float(np.sum(f * p) / np.sum(p)),
        "peak_f": float(f[np.argmax(p)]),
    }
    _, a = sig.amplitude_spectrum(c, sig.hann(len(c)))   # one-second record: 1 Hz bins
    out["side_db"] = float(20 * np.log10((a[25] + a[75]) / 2 / a[50]))
    return out


def section_d():
    print("\nSection D. Features for all 120 records (Welch, 1,024-sample Hann segments, half overlap)")
    rows = []
    for k in range(120):
        v, c = sig.record(k)
        if k in G_RECORDS:
            v = v / sig.G
        rows.append((k, k % 4 == 3, features(v, c)))
    for key, label in (("band_ms", "band mean square"), ("band_frac", "band fraction"), ("centroid", "centroid (Hz)"),
                       ("peak_f", "peak frequency (Hz)"), ("side_db", "current sidebands (dB)")):
        h = [r[2][key] for r in rows if not r[1]]
        fl = [r[2][key] for r in rows if r[1]]
        print(f"  {label:24s} healthy {min(h):10.4f} to {max(h):10.4f}   faulty {min(fl):10.4f} to {max(fl):10.4f}")
    print("  records logged in g (vibration divided by 9.80665):")
    for k in G_RECORDS:
        v, c = sig.record(k)
        a, b = features(v, c), features(v / sig.G, c)
        print(f"    R{k + 1:03d}: band mean square {a['band_ms']:.5f} -> {b['band_ms']:.7f} (ratio {a['band_ms'] / b['band_ms']:.2f});"
              f" band fraction {a['band_frac']:.4f} -> {b['band_frac']:.4f}; centroid {a['centroid']:.1f} -> {b['centroid']:.1f} Hz")
    v, c = sig.record(3)
    a, b = features(v, c), features(v / sig.G, c)
    hmax = max(r[2]["band_ms"] for r in rows if not r[1] and r[0] not in G_RECORDS)
    print(f"  what if R004 (faulty) had been logged in g: band mean square {a['band_ms']:.4f} -> {b['band_ms']:.4f}"
          f" (largest healthy value in m/s^2: {hmax:.4f}); band fraction {a['band_frac']:.4f} -> {b['band_frac']:.4f}")
    return rows


def burst_envelope():
    """The planted burst envelope of a faulty record, 2 exp(-DECAY * tau), from the generator's own constants."""
    t = np.arange(FS) / FS
    tau = (t * sig.gen_signals.FAULT_RATE) % 1.0 / sig.gen_signals.FAULT_RATE
    return 2.0 * np.exp(-sig.gen_signals.DECAY * tau)


def section_e(vf):
    print("\nSection E. One pass against zero-phase: lag of the band-passed burst envelope behind the planted one, R004")
    ref = burst_envelope()
    lags = {}
    for name, y in (("one pass", ss.sosfilt(SOS, vf)), ("zero-phase", ss.sosfiltfilt(SOS, vf))):
        env = np.abs(ss.hilbert(y))
        xc = [np.dot(ref[1000:11000], env[1000 + L:11000 + L]) for L in range(-40, 41)]
        lags[name] = int(np.argmax(xc)) - 40
        print(f"  {name:10s} {lags[name]:+d} samples ({1000 * lags[name] / FS:+.2f} ms)")
    return lags


if __name__ == "__main__":
    vh, _ = sig.record(0)
    vf, _ = sig.record(3)
    section_a(vh, vf)
    section_b(vf)
    section_c(vh, vf)
    section_d()
    section_e(vf)
