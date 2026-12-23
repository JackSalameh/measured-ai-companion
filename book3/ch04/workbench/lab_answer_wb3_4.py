"""Answer to the lab of chapter 4 (Volume III): rank-2 adapters against full fine-tuning with 100 sequences."""
import copy

import tasks4 as t4
import trainkit as tk

Xtr, Atr, Btr = t4.make(4000, 4101)
Xte, Ate, Bte = t4.make(2000, 4102)
base = tk.Model(t4.VOCAB, t4.N, 16, 32, 4201)
base.add_head("A", 4)
tk.train(base, "A", Xtr, Atr, "full", 3000, 3e-3, 64, 4301)
print("method          trainable   task B (95% CI)              task A merged")
for name, mode in (("LoRA r=2", "lora"), ("full", "full")):
    kb = ka = 0
    for s in range(3):
        m = copy.deepcopy(base)
        m.add_head("B", 4)
        if mode == "lora":
            m.add_lora(("Wq", "Wv"), 2, 2, 4401 + s)
        n = tk.train(m, "B", Xtr[:100], Btr[:100], mode, 1500, 3e-3, 32, 4302 + s)
        kb += tk.accuracy(m, "B", Xte, Bte)[0]
        ka += tk.accuracy(m, "A", Xte, Ate)[0]
    lo, hi = tk.wilson(kb, 6000)
    print(f"{name:<15} {n:>9}   {kb / 6000:.1%} ({lo:.1%} to {hi:.1%})   {ka / 6000:>13.1%}")
