"""Chapter 2 examples: the DFT by hand, resolution and zero-padding.

Example 1: the DFT of x = [1, 2, 0, -1] computed from the definition X[k] = sum_n x[n] exp(-2 pi i k n / N)
and checked against the FFT.
Example 2: two tones 2 Hz apart (100 Hz and 102 Hz, equal amplitude) at 1,000 samples per second.
With 250 samples the bins are 4 Hz apart; padding those 250 samples with zeros to 1,000 points draws the
spectrum on a 1 Hz grid but cannot separate the tones. With 1,000 samples the tones are 2 bins apart:
the rectangular window (main lobe 2 bins wide) separates them, the Hann window (4 bins) does not;
2,000 samples under Hann put them 4 bins apart and separate them. Near the limit the result depends on the\ntones' phases and on where they fall between bins, so the example repeats the test over six such cases.
Example 3: a two-tone signal (50 Hz and 400 Hz, amplitude 1 each, fs = 2000 Hz, 2 s) through four filters:
Butterworth low-pass, high-pass and band-pass (IIR, order 4) and a 101-tap FIR low-pass (Hamming window
method). The output amplitude of each tone is read from the last second, after the start-up transient.
"""
import numpy as np
import scipy.signal as ss


def dft(x):
    n = len(x)
    k = np.arange(n)
    return np.array([np.sum(x * np.exp(-2j * np.pi * kk * k / n)) for kk in k])


def example1():
    x = np.array([1.0, 2.0, 0.0, -1.0])
    X = dft(x)
    print("Example 1. DFT of x = [1, 2, 0, -1]")
    for k, v in enumerate(X):
        print(f"  X[{k}] = {v.real:+.0f} {v.imag:+.0f}i")
    print(f"  largest difference from numpy.fft.fft: {np.max(np.abs(X - np.fft.fft(x))):.1e}")
    print(f"  Parseval: sum x^2 = {np.sum(x ** 2):.0f}, sum |X|^2 / N = {np.sum(np.abs(X) ** 2) / 4:.0f}")


def peaks(a, lo, hi, freqs, rel_db=-3.0):
    """Local maxima of a between lo and hi Hz that stand within rel_db of the largest one."""
    sel = (freqs >= lo) & (freqs <= hi)
    idx = np.where(sel)[0]
    top = a[idx].max()
    out = []
    for i in idx:
        if a[i] >= a[i - 1] and a[i] > a[i + 1] and 20 * np.log10(a[i] / top) >= rel_db:
            out.append(freqs[i])
    return out


def example2():
    fs = 1000
    print("\nExample 2. Tones at 100 Hz and 102 Hz, fs = 1000 Hz")
    cases = [("250 samples, Hann", 250, 250, True), ("250 padded to 1000, Hann", 250, 1000, True),
             ("1000 samples, Hann", 1000, 1000, True), ("1000 samples, rectangular", 1000, 1000, False),
             ("2000 samples, Hann", 2000, 2000, True)]
    for label, n, nfft, hann in cases:
        t = np.arange(n) / fs
        x = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 102 * t)
        w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n) if hann else np.ones(n)
        a = np.abs(np.fft.rfft(x * w, nfft))
        f = np.arange(len(a)) * fs / nfft
        p = peaks(a, 90, 112, f)
        print(f"  {label:27s} bin spacing {fs / nfft:4.1f} Hz  peaks between 90 and 112 Hz: {', '.join(f'{v:.0f}' for v in p)}")
    print("  the same tones 2 Hz apart, second tone shifted in phase by 0, 1/4 and 1/2 cycle, both tones on bins or")
    print("  both moved up by half a bin: how many of the 6 cases show two peaks")
    for label, n, hann in (("1000 samples, Hann", 1000, True), ("1000 samples, rectangular", 1000, False),
                           ("2000 samples, Hann", 2000, True), ("2000 samples, rectangular", 2000, False)):
        t = np.arange(n) / fs
        w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n) if hann else np.ones(n)
        f = np.arange(n // 2 + 1) * fs / n
        ok = 0
        for f1 in (100.0, 100.0 + 0.5 * fs / n):
            for ph in (0.0, np.pi / 2, np.pi):
                x = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * (f1 + 2) * t + ph)
                ok += len(peaks(np.abs(np.fft.rfft(x * w)), 90, 112, f)) == 2
        print(f"  {label:27s} {ok} of 6")


def tone_amplitude(y, f, fs):
    """Least-squares amplitude of a sinusoid of frequency f in y."""
    t = np.arange(len(y)) / fs
    A = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.hypot(*c))


def example3():
    fs = 2000
    t = np.arange(2 * fs) / fs
    x = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 400 * t)
    filters = [("IIR low-pass, cutoff 150 Hz", ss.butter(4, 150, "lowpass", fs=fs, output="sos"), None),
               ("IIR high-pass, cutoff 150 Hz", ss.butter(4, 150, "highpass", fs=fs, output="sos"), None),
               ("IIR band-pass, 300 to 500 Hz", ss.butter(4, [300, 500], "bandpass", fs=fs, output="sos"), None),
               ("FIR low-pass, 101 taps, 150 Hz", None, ss.firwin(101, 150, fs=fs))]
    print("\nExample 3. Tones at 50 Hz and 400 Hz (amplitude 1), fs = 2000 Hz; output amplitude, last second")
    print(f"  {'filter':32s} {'50 Hz':>7s} {'400 Hz':>7s} {'400 Hz, two passes':>19s}")
    for name, sos, b in filters:
        one = ss.sosfilt(sos, x) if b is None else ss.lfilter(b, 1.0, x)
        two = ss.sosfiltfilt(sos, x) if b is None else ss.filtfilt(b, 1.0, x)
        a50, a400 = tone_amplitude(one[fs:], 50, fs), tone_amplitude(one[fs:], 400, fs)
        z400 = tone_amplitude(two[fs // 2:-fs // 2], 400, fs)
        print(f"  {name:32s} {a50:7.4f} {a400:7.4f} {z400:19.6f}")
    w, h = ss.sosfreqz(ss.butter(4, 150, "lowpass", fs=fs, output="sos"), worN=[150.0], fs=fs)
    print(f"  IIR low-pass gain at its cutoff: {abs(h[0]):.4f} ({20 * np.log10(abs(h[0])):.2f} dB)")
    _, h = ss.freqz(ss.firwin(101, 150, fs=fs), worN=[150.0], fs=fs)
    print(f"  FIR low-pass gain at its cutoff: {abs(h[0]):.4f} ({20 * np.log10(abs(h[0])):.2f} dB)")


if __name__ == "__main__":
    example1()
    example2()
    example3()
