"""Latency of the chapter's 1-D network, one segment at a time (batch 1), float32 and float64 numpy forward
pass of Volume II's nn module. Median of 7 repetitions of 50 calls, in milliseconds. Writes recorded/time7.json.
Run after wb3_7_a_shift_conformal.py (which saves out/net_load0.npz). The numbers belong to the machine
that ran it; the chapter prints them with that machine named."""
import json
import platform
import statistics
import time

import numpy as np

import edge7 as E

net = E.cnn.make(711)
z = np.load(E.HERE / "out" / "net_load0.npz")
for i, layer in enumerate(net.layers):
    for k in getattr(layer, "p", {}):
        layer.p[k] = z[f"{i}_{k}"]
x = np.random.default_rng(7205).standard_normal((1, 1, 2048))
out = {}
for name, dt in (("float64", np.float64), ("float32", np.float32)):
    for layer in net.layers:
        for k in getattr(layer, "p", {}):
            layer.p[k] = layer.p[k].astype(dt)
    xx = x.astype(dt)
    reps = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(50):
            net.forward(xx)
        reps.append((time.perf_counter() - t0) / 50 * 1000)
    out[name + "_ms"] = round(statistics.median(reps), 3)
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
import os
out.update(cpu=cpu, cores=os.cpu_count(), python=platform.python_version(), numpy=np.__version__,
           segment_ms=round(2048 / 12000 * 1000, 1))
print(json.dumps(out))
json.dump(out, open(E.HERE / "recorded" / "time7.json", "w"), indent=1)
