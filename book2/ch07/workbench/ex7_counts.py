"""ex7_counts: parameters and arithmetic of published transformer configurations, counted from the formulas.

Every count states its assumptions, because no paper gives every detail. Configurations come from the
papers (see the chapter's ledger rows); nothing here is read from a model file.

  1. Vaswani et al. 2017, base and big (Table 3): encoder-decoder, N = 6, shared embedding of about 37,000
     tokens (English-German, section 5.1), sinusoidal positions (no parameters), a bias in every linear
     layer, a gain and a bias in every layer normalization, no final normalization.
  2. Radford et al. 2019 (GPT-2), four sizes (Table 2): decoder-only, vocabulary 50,257, context 1,024,
     learned positions, d_ff = 4 d_model, biases everywhere, two normalizations per block and one final,
     output layer shared with the token embedding.
  3. Jiang et al. 2024 (Mixtral), Table 1: 32 layers, d_model 4,096, 32 query heads and 8 key-value heads
     of 128, 8 experts of hidden size 14,336 with three matrices each (gated feed-forward), top-2 routing,
     vocabulary 32,000. Assumed: no biases, one weight vector per normalization (two per layer and one final),
     a router of d_model x 8, separate input and output embeddings.
  4. Arithmetic per layer (multiply-add counted as 2 operations) and the length at which attention's share
     overtakes the rest; size of one attention-weight matrix.
"""
import math

V_EN_DE = 37000


def vaswani(d, d_ff, n_layers=6, vocab=V_EN_DE):
    att = 4 * d * d + 4 * d
    ffn = 2 * d * d_ff + d_ff + d
    ln = 2 * d
    enc = n_layers * (att + ffn + 2 * ln)
    dec = n_layers * (2 * att + ffn + 3 * ln)
    return enc + dec + vocab * d, enc, dec


def gpt2(n_layers, d, vocab=50257, ctx=1024):
    block = (4 * d * d + 4 * d) + (2 * d * 4 * d + 4 * d + d) + 2 * 2 * d
    return vocab * d + ctx * d + n_layers * block + 2 * d


def mixtral(n_layers=32, d=4096, n_heads=32, n_kv=8, head=128, hidden=14336, experts=8, top_k=2, vocab=32000):
    att = d * n_heads * head + 2 * d * n_kv * head + n_heads * head * d
    expert = 3 * d * hidden
    per_layer_shared = att + d * experts + 2 * d
    total = n_layers * (per_layer_shared + experts * expert) + 2 * vocab * d + d
    active = n_layers * (per_layer_shared + top_k * expert) + 2 * vocab * d + d
    return total, active, att, expert


def vocab_range(d, d_ff, printed_millions):
    """Vocabulary sizes for which the count rounds to the printed figure (in millions)."""
    _, enc, dec = vaswani(d, d_ff)
    lo = (printed_millions - 0.5) * 1e6 - enc - dec
    hi = (printed_millions + 0.5) * 1e6 - enc - dec
    return math.ceil(lo / d), math.floor(hi / d)


def flops_per_layer(n, d, d_ff):
    proj = 2 * n * 4 * d * d
    att = 2 * n * n * d * 2
    ffn = 2 * n * 2 * d * d_ff
    return proj, att, ffn


def main():
    print("ex7_counts  Parameters and arithmetic from published configurations")
    print("1  Vaswani et al. 2017 (vocabulary 37,000 shared; biases; no position parameters)")
    for name, d, d_ff, printed in (("base", 512, 2048, 65), ("big", 1024, 4096, 213)):
        total, enc, dec = vaswani(d, d_ff)
        lo, hi = vocab_range(d, d_ff, printed)
        print(f"   {name:<4} encoder {enc:,}  decoder {dec:,}  embedding {V_EN_DE * d:,}  total {total:,}"
              f"  ({total / 1e6:.1f} million; paper {printed})")
        print(f"        vocabulary sizes that would round to {printed} million: {lo:,} to {hi:,}")
    no_bias = vaswani(512, 2048)[0] - 6 * (4 * 512 + 2048 + 512) - 6 * (2 * 4 * 512 + 2048 + 512)
    print(f"   base without any bias: {no_bias:,}")
    print("2  GPT-2 (Radford et al. 2019): vocabulary 50,257, context 1,024, d_ff = 4 d_model")
    for (layers, d, printed) in ((12, 768, 117), (24, 1024, 345), (36, 1280, 762), (48, 1600, 1542)):
        c = gpt2(layers, d)
        print(f"   {layers:>2} layers, d_model {d:>4}: {c:>13,}  ({c / 1e6:7.1f} million; paper {printed})")
    print("3  Mixtral (Jiang et al. 2024): 8 experts, 2 active per token")
    total, active, att, expert = mixtral()
    print(f"   attention per layer {att:,}; one expert {expert:,}; eight experts {8 * expert:,}")
    small = 32 * (4096 * 8 + 2 * 4096) + 4096
    print(f"   routers and normalizations together: {small:,} ({100 * small / total:.3f}% of the total)")
    print(f"   total {total:,} ({total / 1e9:.1f} billion; paper 47B)  active per token {active:,}"
          f" ({active / 1e9:.1f} billion; paper 13B); active share {active / total:.2f}")
    print("4  Arithmetic per layer, d_model 512, d_ff 2048 (multiply-add = 2 operations)")
    d, d_ff = 512, 2048
    for n in (512, 1024, 3072, 8192, 32768):
        proj, att, ffn = flops_per_layer(n, d, d_ff)
        tot = proj + att + ffn
        print(f"   n {n:>6}: projections {proj / 1e9:8.2f} G  attention {att / 1e9:8.2f} G  "
              f"feed-forward {ffn / 1e9:8.2f} G  attention share {att / tot:.2f}")
    print(f"   with d_ff = 4 d, the n^2 terms (4 n^2 d) equal the rest (24 n d^2) when n = 6 d = {6 * d:,}")
    for n in (2048, 32768):
        b = n * n * 4
        print(f"   one {n:,} x {n:,} weight matrix of 4-byte numbers, if stored whole: {b / 1e6:,.1f} MB"
              f" = {b / 2**20:,.0f} MiB (per head, per layer)")


if __name__ == "__main__":
    main()
