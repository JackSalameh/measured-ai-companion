"""WB3.4-b Forgetting and distillation.

Part 1 tunes the base model of WB3.4-a on task B (300 sequences, full fine-tuning) and scores task A every 100
steps, four ways: plain fine-tuning; replay (each step followed by a step on a batch of task-A data);
elastic weight consolidation (Kirkpatrick et al. 2017), a penalty lambda/2 * sum F_i (w_i - w_A,i)^2 with F the
diagonal Fisher information of the model's predictions on 500 task-A sequences; three strengths; and a rank-4 adapter
that is removed when task A is served.
Part 2 distills a teacher (width 16, fully trained on task B with 4,000 sequences) into a student of width 8:
from 200 labelled sequences (hard labels), from the teacher's soft targets on the same 200 at temperature 2
(loss scaled by T^2, Hinton et al. 2015), from soft targets on 4,000 new unlabelled sequences, and from 4,000 labels;
5 seeds each, reported per seed, with a paired t interval for soft minus hard on the same 200.
Part 3 computes the memory needed to fine-tune a 65-billion-parameter model in four ways (QLoRA arithmetic).
Seeds 4101 to 4806. Run: python wb3_4_b_forget_distil.py (about 40 s)."""
import copy
import math

import numpy as np

import tasks4 as t4
import trainkit as tk

Xtr, Atr, Btr = t4.make(4000, 4101)
Xte, Ate, Bte = t4.make(2000, 4102)
base = tk.Model(t4.VOCAB, t4.N, 16, 32, 4201)
base.add_head("A", 4)
tk.train(base, "A", Xtr, Atr, "full", 3000, 3e-3, 64, 4301)

print("Part 1. Task A accuracy while tuning on task B (300 sequences, 1,500 steps)")
fisher = {k: np.zeros_like(v) for k, v in base.p.items()}
for i in range(500):                      # F_i = E_x E_{y ~ model} (d log p(y|x) / d w_i)^2, over 500 task-A inputs
    lg, c = base.forward(Xtr[i:i + 1], "A")
    p = tk.softmax(lg)[0]
    for yy in range(4):
        _, d = tk.xent(lg, np.array([yy]))
        ge, _, _ = base.backward(d, c)
        for k in fisher:
            fisher[k] += p[yy] * ge[k] ** 2 / 500
anchor = {k: v.copy() for k, v in base.p.items()}
print(f"Fisher information: {sum(v.size for v in fisher.values())} entries, mean {np.mean(np.concatenate([v.ravel() for v in fisher.values()])):.2e}")
curves, finals = {}, {}
for name in ("plain fine-tuning", "replay", "EWC, lambda 1e4", "EWC, lambda 3e4", "EWC, lambda 1e5", "EWC, lambda 1e6", "adapter r=4, removed for A"):
    m = copy.deepcopy(base)
    m.add_head("B", 4)
    pts = []
    probe = lambda step, m=m, pts=pts, name=name: pts.append((step, tk.accuracy(*_served(m, name), Xte, Ate)[0] / len(Xte)))

    def _served(mm, nm):
        if nm.startswith("adapter"):
            mm2 = copy.copy(mm)
            mm2.lora = {}
            return mm2, "A"
        return mm, "A"
    kw = {}
    mode = "full"
    if name == "replay":
        kw["replay"] = (Xtr[2000:], Atr[2000:], "A")
    if name.startswith("EWC"):
        lam = float(name.split()[-1])
        kw["penalty"] = lambda mm, lam=lam: {k: lam * fisher[k] * (mm.p[k] - anchor[k]) for k in fisher}
    if name.startswith("adapter"):
        m.add_lora(("Wq", "Wv"), 4, 4, 4401)
        mode = "lora"
    tk.train(m, "B", Xtr[:300], Btr[:300], mode, 1500, 3e-3, 32, 4302, every=100, probe=probe, **kw)
    curves[name] = pts
    kb = tk.accuracy(m, "B", Xte, Bte)[0]
    finals[name] = (pts[-1][1], kb / len(Xte))
    if name == "plain fine-tuning":
        pa = tk.logits_all(m, "A", Xte).argmax(1)
        pb = tk.logits_all(m, "B", Xte).argmax(1)
        same_as_b = (np.mean(pa == pb), np.mean(pa == Bte))
print("method                         task A after   task A lowest   task B after")
for name, pts in curves.items():
    print(f"{name:<30} {finals[name][0]:>12.1%}   {min(p[1] for p in pts):>13.1%}   {finals[name][1]:>12.1%}")
print(f"after plain fine-tuning the task-A head agrees with the task-B head on {same_as_b[0]:.1%} of test sequences and gives "
      f"the first marker on {same_as_b[1]:.1%}; the true answers of A and B coincide on {np.mean(Ate == Bte):.1%}")
print("one seed per method (seed 4302)")
print("task A accuracy every 100 steps, plain fine-tuning: " + " ".join(f"{p[1]:.2f}" for p in curves["plain fine-tuning"]))
print("task A accuracy every 100 steps, replay: " + " ".join(f"{p[1]:.2f}" for p in curves["replay"]))
print("task A accuracy every 100 steps, EWC 1e5: " + " ".join(f"{p[1]:.3f}" for p in curves["EWC, lambda 1e5"]))
np.save("expected/curves4.npy", np.array([[p[1] for p in curves[k]] for k in curves]))

print("\nPart 2. Distilling the task-B teacher into a smaller student (5 seeds)")
teacher = tk.Model(t4.VOCAB, t4.N, 16, 32, 4501)
teacher.add_head("B", 4)
tk.train(teacher, "B", Xtr, Btr, "full", 3000, 3e-3, 64, 4502)
kt = tk.accuracy(teacher, "B", Xte, Bte)[0]
print(f"teacher: width 16, {teacher.count('encoder') + teacher.count('B')} parameters, trained on the 4,000 labelled training "
      f"sequences, task B {kt}/{len(Xte)} = {kt / len(Xte):.1%}")
Xnew, _, _ = t4.make(4000, 4103)      # new inputs, never labelled, for the transfer set
TEMP = 2.0
per = {}
for label, kind, X, yl in (("hard labels, 200", "hard", Xtr[:200], Btr[:200]), ("soft targets, same 200", "soft", Xtr[:200], None),
                           ("soft targets, 4,000 new unlabelled", "soft", Xnew, None), ("hard labels, 4,000", "hard", Xtr, Btr)):
    per[label] = []
    for s in range(5):
        st = tk.Model(t4.VOCAB, t4.N, 8, 8, 4601 + s)
        st.add_head("B", 4)
        if kind == "hard":
            tk.train(st, "B", X, yl, "full", 3000, 3e-3, 32, 4701 + s)
        else:
            soft = tk.softmax(tk.logits_all(teacher, "B", X) / TEMP)
            tk.train(st, "B", X, None, "full", 3000, 3e-3, 32, 4701 + s, soft=soft, T=TEMP)
        per[label].append(tk.accuracy(st, "B", Xte, Bte)[0] / len(Xte))
nst = st.count("encoder") + st.count("B")
print(f"student: width 8, {nst} parameters ({nst / (teacher.count('encoder') + teacher.count('B')):.0%} of the teacher)")
print("student trained on                    mean     per seed")
for label, accs in per.items():
    print(f"{label:<36} {np.mean(accs):>6.1%}   " + " ".join(f"{a:.1%}" for a in accs))
dif = np.array(per["soft targets, same 200"]) - np.array(per["hard labels, 200"])
sd = dif.std(ddof=1)
t975 = 2.776            # Student t, 4 degrees of freedom
print(f"soft minus hard on the same 200, paired by seed: mean {dif.mean() * 100:.2f} points, SD {sd * 100:.2f}, "
      f"95% interval {100 * (dif.mean() - t975 * sd / math.sqrt(5)):.2f} to {100 * (dif.mean() + t975 * sd / math.sqrt(5)):.2f} points")

print("\nPart 3. Memory to fine-tune a 65-billion-parameter model (weights, gradients and optimizer states only)")
P = 65e9
GB = 1e9
lora_share = 0.002            # adapters equal to 0.2% of the weights (Dettmers et al. 2023)
la = P * lora_share
full16 = P * (2 + 2 + 8)       # 16-bit weights and gradients, two 32-bit Adam moments
print(f"full 16-bit fine-tuning with Adam (2 + 2 + 8 bytes per parameter): {full16 / GB:,.0f} GB; "
      f"a 32-bit master copy of the weights would add {P * 4 / GB:,.0f} GB")
lora16 = P * 2 + la * (2 + 2 + 8)
print(f"LoRA on 16-bit weights, adapters 0.2% of the weights: {P * 2 / GB:.0f} GB of weights + {la * 12 / GB:.1f} GB for adapters, "
      f"their gradients and Adam moments = {lora16 / GB:.1f} GB")
nf4 = P * 4 / 8
c1 = P * 32 / 64 / 8
dq = P * (8 / 64 + 32 / (64 * 256)) / 8
print(f"4-bit weights: {nf4 / GB:.1f} GB; one 32-bit constant per block of 64: +{c1 / GB:.2f} GB (0.5 bits per parameter); "
      f"with double quantization: +{dq / GB:.2f} GB ({8 / 64 + 32 / (64 * 256):.3f} bits per parameter), a saving of {(c1 - dq) / GB:.2f} GB")
qlora = nf4 + dq + la * (2 + 2 + 8)
print(f"QLoRA: {nf4 / GB:.1f} + {dq / GB:.2f} + {la * 12 / GB:.1f} = {qlora / GB:.1f} GB, before activations, against 48 GB on one GPU")
