"""Export for the MATLAB check (G5): the base model, one adapted model (rank 4 on Wq and Wv, seed 0 of WB3.4-a
Part 3) and the first 200 test sequences with both labels, as JSON (g5_ch04.json)."""
import copy
import json

import tasks4 as t4
import trainkit as tk

Xtr, Atr, Btr = t4.make(4000, 4101)
Xte, Ate, Bte = t4.make(2000, 4102)
base = tk.Model(t4.VOCAB, t4.N, 16, 32, 4201)
base.add_head("A", 4)
tk.train(base, "A", Xtr, Atr, "full", 3000, 3e-3, 64, 4301)
m = copy.deepcopy(base)
m.add_head("B", 4)
m.add_lora(("Wq", "Wv"), 4, 4, 4401)
tk.train(m, "B", Xtr[:300], Btr[:300], "lora", 1500, 3e-3, 32, 4302)
X = Xte[:200]
out = {"P": base.P.tolist(), "p": {k: v.tolist() for k, v in base.p.items()},
       "heads": {h: {k: v.tolist() for k, v in m.heads[h].items()} for h in ("A", "B")},
       "lora": {k: {kk: vv.tolist() for kk, vv in d.items()} for k, d in m.lora.items()}, "scale": m.scale,
       "X": X.tolist(), "yA": Ate[:200].tolist(), "yB": Bte[:200].tolist(),
       "py": {"base_A": tk.accuracy(base, "A", X, Ate[:200])[0], "adapted_B": tk.accuracy(m, "B", X, Bte[:200])[0],
              "adapted_A": tk.accuracy(m, "A", X, Ate[:200])[0],
              "logit_B_first": tk.logits_all(m, "B", X[:1])[0].tolist()}}
json.dump(out, open("g5_ch04.json", "w"))
print(out["py"])
