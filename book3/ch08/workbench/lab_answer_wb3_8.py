"""Lab answer, chapter 8 (Volume III): an L1 sparse autoencoder against a TopK one (Gao et al. 2025) on the
S = 0.97 toy model of WB3.8-b. Same data and seeds; 5 and 10 latents; k = 1 and 2. Recovery = smallest, over
the 5 features, of the largest cosine between a decoder column and the feature direction W_i."""
import numpy as np

import sup8 as T

I = 0.7 ** np.arange(5)


def main():
    W, b, _ = min([T.train_toy(5, 2, 0.97, I, s) for s in range(8200, 8205)], key=lambda r: r[2])
    Wn = W / np.linalg.norm(W, axis=0)
    X = T.features(np.random.default_rng(8211), 200000, 5, 0.97)
    Htr = X[(X > 0).any(1)] @ W.T
    Xt = T.features(np.random.default_rng(8212), 50000, 5, 0.97)
    Hte = Xt[(Xt > 0).any(1)] @ W.T
    var = np.mean(np.sum((Hte - Hte.mean(0)) ** 2, 1))
    print("Lab WB3.8: L1 against TopK sparse autoencoders on the S = 0.97 toy model (seeds 8220-8222)")
    print(f"  {'method':<18}{'latents':>8}{'MSE/var':>10}{'recovery by seed':>26}{'seeds with all 5':>18}")
    cases = [("L1, lam 0.3", 5, None), ("L1, lam 0.3", 10, None), ("TopK, k = 1", 5, 1), ("TopK, k = 1", 10, 1),
             ("TopK, k = 2", 5, 2), ("TopK, k = 2", 10, 2)]
    for name, d, k in cases:
        mins, rel = [], []
        for seed in (8220, 8221, 8222):
            if k is None:
                P = T.train_sae(Htr, d, 0.3, seed, lr=3e-3)
                C = T.sae_codes(P, Hte)
            else:
                P = T.train_sae_topk(Htr, d, k, seed)
                C, _ = T.topk_codes(P, Hte, k)
            rel.append(np.mean(np.sum((C @ P[2].T + P[3] - Hte) ** 2, 1)) / var)
            mins.append((Wn.T @ P[2]).max(1).min())
        print(f"  {name:<18}{d:8d}{np.mean(rel):10.4f}{'':6}" + " ".join(f"{m:6.2f}" for m in mins)
              + f"{sum(m >= 0.95 for m in mins):12d} of 3")


if __name__ == "__main__":
    main()
