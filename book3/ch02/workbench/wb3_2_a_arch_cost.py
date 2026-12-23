"""WB3.2-a Architecture cost calculator: what mixture-of-experts layers, attention variants and
state-space layers cost in parameters, memory and arithmetic, for one published configuration.

Configuration: Mixtral (Jiang et al. 2024, Table 1; L-454): d_model 4096, 32 layers, 32 query heads,
8 key-value heads, head size 128, feed-forward width 14336, 8 experts, top 2, vocabulary 32000,
context 32768. Counting method as Volume II, chapter 8 (L-474), recomputed here independently.
State-space numbers use the Mamba settings E = 2 and N = 16 (Gu and Dao 2023; L-550).
Load-balancing loss as Switch Transformers, Eq. 4 (L-553)."""
import math

C = dict(vocab=32000, d=4096, layers=32, heads=32, kv_heads=8, head_dim=128, d_ff=14336,
         experts=8, top_k=2, context=32768)
GiB = 2 ** 30


def mixtral_params(c, experts=None, top_k=None):
    """Total and active parameters: attention (no biases), router, two RMSNorm vectors per layer,
    SwiGLU experts with three d x d_ff matrices, untied embedding and output, final norm."""
    n_exp = experts if experts is not None else c["experts"]
    k = top_k if top_k is not None else c["top_k"]
    d, hd = c["d"], c["head_dim"]
    att = 2 * d * c["heads"] * hd + 2 * d * c["kv_heads"] * hd
    expert = 3 * d * c["d_ff"]
    router = d * n_exp if n_exp > 1 else 0
    shared = att + router + 2 * d
    rest = 2 * c["vocab"] * d + d
    return c["layers"] * (shared + n_exp * expert) + rest, c["layers"] * (shared + k * expert) + rest


def kv_bytes(c, kv_heads, tokens, bytes_per=2, window=None):
    held = tokens if window is None else min(tokens, window)
    return 2 * c["layers"] * kv_heads * c["head_dim"] * bytes_per * held


def ssm_state_bytes(c, n_state=16, expand=2, bytes_per=2):
    """Recurrent state of a Mamba-style stack with the same d_model and layer count: per layer
    expand * d channels, each with an N-number state (the short convolution's few numbers ignored)."""
    return c["layers"] * expand * c["d"] * n_state * bytes_per


def switch_aux(f, P):
    N = len(f)
    return N * sum(a * b for a, b in zip(f, P))


print("Part 1. Mixture of experts: total and active parameters (Mixtral configuration)")
tot, act = mixtral_params(C)
print(f"8 experts, top 2: total {tot:,}, active per token {act:,} ({act / tot:.1%})")
assert (tot, act) == (46_702_792_704, 12_879_925_248), "does not match Volume II, ch 8 (L-474)"
dense_tot, _ = mixtral_params(C, experts=1, top_k=1)
print(f"same model with one feed-forward block per layer (dense): {dense_tot:,}")
for n, k in ((8, 1), (16, 2), (64, 2)):
    t, a = mixtral_params(C, experts=n, top_k=k)
    print(f"{n:>2} experts, top {k}: total {t:,}, active {a:,} ({a / t:.1%})")
print("training and inference arithmetic per token scale with the active count (about 2 x active FLOPs forward);"
      " memory for the weights scales with the total")

print("\nPart 2. Router: capacity and the Switch load-balancing loss (alpha omitted)")
tokens, n_exp = 4096, 8
for cf in (1.0, 1.25, 2.0):
    print(f"capacity factor {cf}: each expert takes at most {math.floor(tokens / n_exp * cf):,} of {tokens:,} tokens")
uniform = [1 / n_exp] * n_exp
print(f"uniform routing: N * sum f_i P_i = {switch_aux(uniform, uniform):.3f}")
skew_f = [0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05]
print(f"skewed routing (f = P = {skew_f}): {switch_aux(skew_f, skew_f):.3f}")
coll = [1.0] + [0.0] * (n_exp - 1)
print(f"collapsed routing (all tokens to one expert): {switch_aux(coll, coll):.3f}")

print("\nPart 3. Key-value cache per sequence, 16-bit numbers")
print("tokens     MHA (32 kv heads)   GQA (8)      MQA (1)      GQA 8 + window 4,096   SSM state (E=2, N=16)")
for n in (4096, 32768, 131072):
    row = [kv_bytes(C, 32, n), kv_bytes(C, 8, n), kv_bytes(C, 1, n), kv_bytes(C, 8, n, window=4096)]
    print(f"{n:>7,}   " + "   ".join(f"{b / GiB:>9.3f} GiB" for b in row) + f"   {ssm_state_bytes(C) / GiB:>9.4f} GiB")
print(f"GQA saving against MHA: {C['heads'] // C['kv_heads']}x; MQA: {C['heads']}x")

print("\nPart 4. Attention-score arithmetic per layer for a whole sequence (multiply-adds, q.k and weights.v)")
d_att = C["heads"] * C["head_dim"]
for n in (4096, 32768, 131072):
    full = n * (n + 1) // 2 * 2 * d_att           # causal: position t attends to t positions
    w = 4096
    win = sum(min(t, w) for t in range(1, n + 1)) * 2 * d_att
    print(f"n {n:>7,}: full causal {full:.3e}, window 4,096 {win:.3e} ({win / full:.1%})")

print("\nPart 5. Position interpolation (Chen et al. 2023): rotary angles stay in the trained range")
L0, L1, hd, base = 2048, 32768, 128, 10000.0
print(f"trained on {L0:,}, extended to {L1:,}: positions scaled by {L0 / L1}")
for i in (0, hd // 2 - 1):
    theta = base ** (-2 * i / hd)
    tr, ex, ip = theta * (L0 - 1), theta * (L1 - 1), theta * (L1 - 1) * L0 / L1
    print(f"pair {i:>2} (angle per position {theta:.3e} rad): largest angle trained {tr:,.3f}, "
          f"extrapolated {ex:,.3f}, interpolated {ip:,.3f}; trained angles cover a full turn: {tr >= 2 * math.pi}")

print("\nPart 6. Time per layer for a whole sequence (multiply-adds): attention scores against a state-space scan")
E_, N_ = 2, 16
for n in (4096, 32768, 131072):
    att = n * (n + 1) // 2 * 2 * d_att
    ssm = 2 * n * E_ * C["d"] * N_                 # per token and channel: update h (N) and read y (N)
    print(f"n {n:>7,}: attention {att:.3e}, scan {ssm:.3e}, ratio {att / ssm:,.0f}")
print("attention grows with n^2, the scan with n; projections and feed-forward layers, linear in n, come on top of both")
