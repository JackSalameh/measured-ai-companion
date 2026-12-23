"""Optional demonstration (D56, V3-h): zero-shot forecasts from Chronos-Bolt-Small for the chapter 6 protocol.

Run on the author's PC (CPU) in the venv of Book3/ts-model:
  python -I chronos_run6.py <model_dir> <series_syn.csv> <series_ims.csv> <out_dir>
For every series and origin of the protocol (forecast6.ORIGINS with horizon 24; forecast6.IMS_ORIGINS with
horizon 6) the model sees y[:origin] only and returns the 0.1, 0.5 and 0.9 quantiles. The median is the point
forecast; the 0.1 and 0.9 quantiles are its own 80% interval. Chronos-Bolt is deterministic (no sampling), so
the file is reproducible on the same library versions. Writes chronos_syn.csv, chronos_ims.csv and
chronos_run.json (versions, timing)."""
import csv
import json
import platform
import sys
import time

import numpy as np
import torch

M, LENGTH, H, N_CAL, N_TEST, STEP = 24, 720, 24, 10, 10, 24
ORIGINS = [LENGTH - STEP * (N_CAL + N_TEST - k) for k in range(N_CAL + N_TEST)]
IMS_H = 6
IMS_ORIGINS = list(range(300, 982 - IMS_H + 1, IMS_H))


def load(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out.setdefault(r["series"], []).append(float(r["y"]))
    return {k: np.array(v) for k, v in out.items()}


def run(pipe, series, origins, h, path, timing):
    rows = []
    for name, y in series.items():
        ctx = [torch.tensor(y[:o], dtype=torch.float32) for o in origins]
        t0 = time.perf_counter()
        q, _ = pipe.predict_quantiles(ctx, prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])
        timing.append((name, len(origins), time.perf_counter() - t0))
        q = q.numpy()
        for k, o in enumerate(origins):
            for i in range(h):
                rows.append([name, o, i + 1, "chronos", f"{q[k, i, 1]:.10g}", f"{q[k, i, 0]:.10g}", f"{q[k, i, 2]:.10g}"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["series", "origin", "h", "method", "point", "lo", "hi"])
        w.writerows(rows)


def main():
    model_dir, syn, ims, out = sys.argv[1:5]
    from chronos import BaseChronosPipeline
    torch.set_num_threads(4)
    pipe = BaseChronosPipeline.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)
    timing = []
    run(pipe, load(syn), ORIGINS, H, out + "/chronos_syn.csv", timing)
    run(pipe, load(ims), IMS_ORIGINS, IMS_H, out + "/chronos_ims.csv", timing)
    import chronos, transformers
    from importlib.metadata import version
    json.dump({"model_dir": model_dir, "torch": torch.__version__, "transformers": transformers.__version__,
               "chronos-forecasting": version("chronos-forecasting"), "python": platform.python_version(),
               "cpu": platform.processor(), "threads": torch.get_num_threads(),
               "timing_s": [{"series": n, "forecasts": k, "seconds": round(s, 3)} for n, k, s in timing]},
              open(out + "/chronos_run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
