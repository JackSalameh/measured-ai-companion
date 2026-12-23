"""WB3.4-a LoRA from scratch.

Part 1 counts trainable parameters: the tiny model of this chapter, and GPT-3 175B with rank-4 adapters on the
query and value projections of every layer (Hu et al. 2022 report a checkpoint of about 35 MB for that setting).
Part 2 trains the base model on task A (most frequent marker). Part 3 adapts it to task B (first marker) with
300 labelled sequences: a new head alone, low-rank adapters of rank 1, 2, 4 and 8 on Wq and Wv, rank 4 on all
four projections, and full fine-tuning; 3 seeds each, accuracy on 2,000 test sequences pooled over the seeds
with a Wilson interval. It also scores task A afterwards: with the adapter folded into the weights, and with
the adapter removed. Part 4 checks that the merged weights give the same outputs as base plus adapter.
Seeds 4101 to 4405. Run: python wb3_4_a_lora.py (about 20 s)."""
import copy

import numpy as np

import tasks4 as t4
import trainkit as tk

NTR, STEPS, LR, BATCH, SEEDS = 300, 1500, 3e-3, 32, 3
D, HID = 16, 32


def lora_count(d_in, d_out, r):
    return r * (d_in + d_out)


print("Part 1. Trainable parameters")
m0 = tk.Model(t4.VOCAB, t4.N, D, HID, 4201)
m0.add_head("A", 4)
print(f"tiny model: width {D}, encoder {m0.count('encoder')} parameters, head {m0.count('A')}")
for r in (1, 2, 4, 8):
    print(f"  adapters of rank {r} on Wq and Wv: 2 x {r} x ({D} + {D}) = {2 * lora_count(D, D, r)}")
L, dm = 96, 12288
gpt = L * 2 * lora_count(dm, dm, 4)
print(f"GPT-3 175B ({L} layers, width {dm:,}), rank 4 on query and value: {L} x 2 x 4 x ({dm:,} + {dm:,}) = {gpt:,} "
      f"parameters, {gpt * 2 / 1e6:.1f} MB at 2 bytes each ({gpt * 2 / 2 ** 20:.1f} MiB); share of 175 billion: {gpt / 175e9:.6%}")

print("\nPart 2. Base model trained on task A")
Xtr, Atr, Btr = t4.make(4000, 4101)
Xte, Ate, Bte = t4.make(2000, 4102)
print(f"training sequences {len(Xtr)}, test sequences {len(Xte)}; test sequences where A and B agree: {np.mean(Ate == Bte):.1%}")
base = tk.Model(t4.VOCAB, t4.N, D, HID, 4201)
base.add_head("A", 4)
tk.train(base, "A", Xtr, Atr, "full", 3000, LR, 64, 4301)
k, n = tk.accuracy(base, "A", Xte, Ate)
print(f"base model on task A: {k}/{n} = {k / n:.1%}; on task B with a head trained on B only: see Part 3")

print("\nPart 3. Adapting to task B with 300 labelled sequences (3 seeds pooled)")
configs = [("new head only", "head", 0, ()), ("LoRA r=1, Wq Wv", "lora", 1, ("Wq", "Wv")),
           ("LoRA r=2, Wq Wv", "lora", 2, ("Wq", "Wv")), ("LoRA r=4, Wq Wv", "lora", 4, ("Wq", "Wv")),
           ("LoRA r=8, Wq Wv", "lora", 8, ("Wq", "Wv")), ("LoRA r=4, all four", "lora", 4, ("Wq", "Wk", "Wv", "Wo")),
           ("full fine-tuning", "full", 0, ())]
print("method                 trainable*  task B accuracy (95% CI)       task A, merged   task A, adapter removed")
rows = {}
for name, mode, r, tg in configs:
    kb = ka = kr = 0
    seeds_b = []
    for s in range(SEEDS):
        m = copy.deepcopy(base)
        m.add_head("B", 4)
        if mode == "lora":
            m.add_lora(tg, r, r, 4401 + s)
        ntrain = tk.train(m, "B", Xtr[:NTR], Btr[:NTR], mode, STEPS, LR, BATCH, 4302 + s)
        kbs = tk.accuracy(m, "B", Xte, Bte)[0]
        kb += kbs
        seeds_b.append(kbs / len(Xte))
        ka += tk.accuracy(m, "A", Xte, Ate)[0]
        if mode == "lora":
            saved = m.lora
            m.lora = {}
            kr += tk.accuracy(m, "A", Xte, Ate)[0]
            m.lora = saved
    N = SEEDS * len(Xte)
    lo, hi = tk.wilson(kb, N)
    removed = f"{kr / N:.1%}" if mode == "lora" else "-"
    rows[name] = (ntrain, kb / N, ka / N)
    print(f"{name:<22} {ntrain:>9}   {kb / N:>6.1%} ({lo:.1%} to {hi:.1%})   {ka / N:>14.1%}   {removed:>23}   [{kb}/{N}]   seeds "
          + " ".join(f"{x:.1%}" for x in seeds_b))

print("* trainable parameters including the new head (676)")
print("\nPart 4. Merging an adapter")
m = copy.deepcopy(base)
m.add_head("B", 4)
m.add_lora(("Wq", "Wv"), 4, 4, 4401)
tk.train(m, "B", Xtr[:NTR], Btr[:NTR], "lora", STEPS, LR, BATCH, 4302)
X0 = m.p["E"][Xte] + m.P
sep = {k: X0 @ m.p[k] + m.scale * (X0 @ m.lora[k]["A"]) @ m.lora[k]["B"] for k in m.lora}   # W0 x + s B A x
m.merge()
fused = {k: X0 @ m.p[k] for k in sep}                                                        # (W0 + s B A) x
print("largest difference, separate low-rank path versus merged matrix, in the projections: "
      + ", ".join(f"{k} {np.abs(sep[k] - fused[k]).max():.2e}" for k in sep))
print(f"parameters after merging: encoder {m.count('encoder')}, adapters {m.count('lora')}: the merged model has the base model's size")
