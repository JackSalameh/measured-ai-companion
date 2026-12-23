"""Chronos-Bolt-Small latency on the author's PC: model load time, then one forecast (context y[:600] of T1,
horizon 24, quantiles 0.1/0.5/0.9) repeated; median of 7 repetitions of 20 calls, in milliseconds."""
import json, statistics, sys, time
import numpy as np, torch
import forecast6 as F
torch.set_num_threads(4)
t0 = time.perf_counter()
from chronos import BaseChronosPipeline
pipe = BaseChronosPipeline.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)
load = time.perf_counter() - t0
x = torch.tensor(F.make_series()["T1"][:600], dtype=torch.float32)
pipe.predict_quantiles([x], prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
reps = []
for _ in range(7):
    t0 = time.perf_counter()
    for _ in range(20):
        pipe.predict_quantiles([x], prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
    reps.append((time.perf_counter() - t0) / 20 * 1000)
out = {"load_s": round(load, 2), "forecast_ms": round(statistics.median(reps), 2), "threads": 4}
print(json.dumps(out)); json.dump(out, open("chronos_time6.json", "w"))
