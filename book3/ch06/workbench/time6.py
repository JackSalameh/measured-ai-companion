"""Times each classical forecaster (run on the author's PC, results in recorded/time6.json): fit on y[:600]
of series T1 (context of 600 values) and forecast 24 steps,
repeated; reports the median of 7 repetitions of 20 fits each, per forecast, in milliseconds."""
import statistics, time, json, platform
import numpy as np
import forecast6 as F
S = F.make_series(); y = S["T1"][:600]
out = {}
for name, f in F.SYN_METHODS.items():
    reps = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(20):
            f(y, 24)
        reps.append((time.perf_counter() - t0) / 20 * 1000)
    out[name] = round(statistics.median(reps), 3)
out["python"] = platform.python_version(); out["numpy"] = np.__version__
print(json.dumps(out)); json.dump(out, open("time6.json", "w"))
