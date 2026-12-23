"""WB3.8-b: superposition in a toy model and recovery by a sparse autoencoder (Volume III, chapter 8).
Five features in two dimensions, importance I_i = 0.7^i (i = 0..4), sparsity S from 0 to 0.99; for each S the
best of 5 seeds (lowest loss on 20,000 fresh samples) is kept. A sparse autoencoder with 5 latents is then
trained on the hidden vectors h of the S = 0.97 model. NumPy only; about a minute."""
import numpy as np

import sup8 as T

N, M = 5, 2
I = 0.7 ** np.arange(N)


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def main():
    print(f"WB3.8-b: toy model, n = {N} features, m = {M} hidden dimensions, importance 0.7^i")
    print(f"  {'S':>5}{'loss':>9}   ||W_i|| (features 1-5)          dimensionality D_i              sum D   represented")
    best = {}
    for S in (0.0, 0.7, 0.9, 0.97, 0.99):
        runs = [T.train_toy(N, M, S, I, seed) for seed in range(8200, 8205)]
        W, b, loss = min(runs, key=lambda r: r[2])
        best[S] = (W, b)
        nrm, Dm = np.linalg.norm(W, axis=0), T.dimensionality(W)
        print(f"  {S:5.2f}{loss:9.4f}   " + " ".join(f"{v:5.2f}" for v in nrm) + "     "
              + " ".join(f"{v:5.2f}" for v in Dm) + f"   {Dm.sum():5.2f}   {int((nrm > 0.5).sum())}")
    W, b = best[0.97]
    rep = np.where(np.linalg.norm(W, axis=0) > 0.5)[0]
    ang = sorted(np.degrees(np.arctan2(W[1, rep], W[0, rep])) % 360)
    gaps = np.diff(ang + [ang[0] + 360])
    print(f"  S = 0.97: directions of the represented features (degrees): " + ", ".join(f"{a:.0f}" for a in ang)
          + "; gaps " + ", ".join(f"{d:.0f}" for d in gaps))
    print(f"  S = 0.97: bias b = " + ", ".join(f"{v:.3f}" for v in b))

    print("\nPolysemantic hidden dimensions (S = 0.97): correlation of h_1 and h_2 with each feature, 20,000 samples")
    g = np.random.default_rng(8210)
    X = T.features(g, 20000, N, 0.97)
    H = X @ W.T
    corr = np.array([[np.corrcoef(H[:, k], X[:, i])[0, 1] for i in range(N)] for k in range(M)])
    for k in range(M):
        print(f"  h_{k + 1}: " + " ".join(f"{v:6.2f}" for v in corr[k]) + f"   features with |r| > 0.3: {int((np.abs(corr[k]) > 0.3).sum())}")

    print("\nSparse autoencoder on h (S = 0.97 model), trained on the 27,963 non-zero vectors of 200,000 samples;")
    print("  20,000 steps, learning rate 0.003, seeds 8220-8222; a feature counts as recovered when a decoder column")
    print("  has cosine >= 0.95 with its direction W_i")
    X = T.features(np.random.default_rng(8211), 200000, N, 0.97)
    X = X[(X > 0).any(1)]
    Htr = X @ W.T
    print(f"  non-zero training vectors: {len(Htr):,}; with exactly one active feature: {((X > 0).sum(1) == 1).mean():.3f}")
    Xte = T.features(np.random.default_rng(8212), 50000, N, 0.97)
    Xte = Xte[(Xte > 0).any(1)]
    Hte = Xte @ W.T
    Wn = W / np.linalg.norm(W, axis=0)
    print(f"  {'latents':>7}{'lam':>6}{'MSE/var':>9}{'active':>8}{'alive':>7}   smallest max-cos by seed   seeds with all 5   mean r")
    for d, lam in ((5, 0.03), (5, 0.1), (5, 0.3), (10, 0.3)):
        mins, ok, rel, act, alive, rs = [], 0, [], [], [], []
        for seed in (8220, 8221, 8222):
            P = T.train_sae(Htr, d, lam, seed, lr=3e-3)
            C = T.sae_codes(P, Hte)
            Hh = C @ P[2].T + P[3]
            rel.append(np.mean(np.sum((Hh - Hte) ** 2, 1)) / np.mean(np.sum((Hte - Hte.mean(0)) ** 2, 1)))
            act.append((C > 0).sum(1).mean())
            alive.append(int((C > 0).any(0).sum()))
            cos = Wn.T @ P[2]
            mins.append(cos.max(1).min())
            ok += int(cos.max(1).min() >= 0.95)
            m_ = cos.argmax(1)
            rs.append(np.mean([np.corrcoef(C[:, m_[i]], Xte[:, i])[0, 1] if C[:, m_[i]].std() > 0 else 0.0 for i in range(N)]))
        print(f"  {d:7d}{lam:6.2f}{np.mean(rel):9.4f}{np.mean(act):8.2f}{np.mean(alive):7.1f}   "
              + " ".join(f"{v:5.2f}" for v in mins) + f"{ok:15d} of 3{np.mean(rs):9.2f}")
    pc = np.linalg.svd(Htr - Htr.mean(0), full_matrices=False)[2]
    print("  principal axes of h (PCA), max |cos| per feature: " + " ".join(f"{v:5.2f}" for v in np.abs(Wn.T @ pc.T).max(1)))
    print("  coordinate axes of h (the 'neurons'), max |cos| per feature: " + " ".join(f"{v:5.2f}" for v in np.abs(Wn).max(0)))


if __name__ == "__main__":
    main()
