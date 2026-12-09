"""G5 support: the Python numbers that wb2_2_b_pipeline.m must reproduce in MATLAB, printed with
full precision. MATLAB regenerates the same records itself (genrec.m and pymt.m)."""
import pathlib, sys
import numpy as np
import scipy.signal as ss
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sig, wb2_2_b_pipeline as P  # noqa: E402


def reference():
    ref = {}
    rec = {k: sig.record(k) for k in (0, 3, 17)}
    for k, (v, c) in rec.items():
        ref[f"r{k}_vib_sum"] = float(np.sum(v)); ref[f"r{k}_vib_ss"] = float(np.sum(v * v)); ref[f"r{k}_cur_ss"] = float(np.sum(c * c))
    for k in (0, 3):
        v, c = rec[k]
        y = ss.sosfiltfilt(P.SOS, v)
        ref[f"r{k}_bandrms"] = float(np.sqrt(np.mean(y ** 2)))
        ref[f"r{k}_bandrms_mid"] = float(np.sqrt(np.mean(y[600:-600] ** 2)))
        f = P.features(v, c)
        for key in ("band_ms", "band_frac", "centroid", "side_db"):
            ref[f"r{k}_{key}"] = f[key]
        ref[f"r{k}_naive_power"] = P.band_power(v[::5], 2400, 450, 750, 256)
        ref[f"r{k}_dec_power"] = P.band_power(ss.decimate(v, 5), 2400, 450, 750, 256)
    v, c = rec[17]
    ref["r17_ratio"] = P.features(v, c)["band_ms"] / P.features(v / sig.G, c)["band_ms"]
    return ref


if __name__ == "__main__":
    for k, v in reference().items():
        print(f"{k} {v:.15g}")
