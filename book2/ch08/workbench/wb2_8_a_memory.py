"""WB2.8-a Memory calculator: weights and key-value cache from a model's configuration.

For each configuration file in configs/ the program counts the parameters (chapter 7's method),
the bytes of the weights at five numeric formats, and the bytes of the key-value cache per token
and at the full context length. It then checks the counts against what was measured:

  * Qwen2.5-0.5B-Instruct against llama.cpp's own report (recorded on the author's PC, 6 Dec 2026):
    parameters, bits per weight of the Q8_0 file, and the cache size it allocated for 4,096 tokens;
  * the tiny model of chapter 7 against the bytes its cache really holds (ex8_kvcache.py).

Formats: float32 (4 bytes), float16 and bfloat16 (2 bytes), and block formats that store b-bit
integers in blocks of 32 weights with one 16-bit scale per block, so b + 16/32 bits per weight
(8.5 bits for 8-bit integers, as llama.cpp's Q8_0; 4.5 for 4-bit). Embeddings are counted like any
other weight. Activations and the runtime's working buffers are not included.

Cache: 2 (keys and values) x layers x key-value heads x head size x bytes per number x tokens.
"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
REC = HERE / "expected" / "recorded"
FORMATS = [("float32", 32), ("float16/bfloat16", 16), ("8-bit blocks", 8 + 16 / 32), ("4-bit blocks", 4 + 16 / 32)]
MiB, GiB = 2 ** 20, 2 ** 30


def params(c, separate_output=False):
    """Parameter count from a configuration (dict); returns total, and active for mixtures of experts."""
    d, h, kv, hd, L = c["d_model"], c["heads"], c["kv_heads"], c["head_dim"], c["layers"]
    q_w, kv_w = d * h * hd, d * kv * hd
    att = 2 * q_w + 2 * kv_w
    bias = {"qkvo": h * hd + 2 * kv * hd + d, "qkv": h * hd + 2 * kv * hd, "none": 0}[c["attn_bias"]]
    expert = c["ffn_matrices"] * d * c["d_ff"] + ((c["d_ff"] + d) if c["ffn_bias"] else 0)
    per_norm = 2 * d if c["norm"] == "layernorm" else d
    n_exp, k = c.get("experts", 1), c.get("top_k", 1)
    router = d * n_exp if n_exp > 1 else 0
    shared = att + bias + router + c["norms_per_layer"] * per_norm
    emb = c["vocab"] * d + (c["context"] * d if c["positions"] == "learned" else 0)
    out = 0 if (c["tied_output"] and not separate_output) else c["vocab"] * d
    final = per_norm if c["final_norm"] else 0
    total = L * (shared + n_exp * expert) + emb + out + final
    active = L * (shared + k * expert) + emb + out + final
    return total, active


def size(b):
    if b >= GiB:
        return f"{b / GiB:,.2f} GiB"
    if b >= MiB:
        return f"{b / MiB:,.1f} MiB"
    return f"{b / 1024:,.1f} KiB"


def kv_bytes(c, tokens, bytes_per=2):
    return 2 * c["layers"] * c["kv_heads"] * c["head_dim"] * bytes_per * tokens


def main():
    print("WB2.8-a  Memory calculator (configs/*.json)")
    cfgs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "configs").glob("*.json"))}
    for key, c in cfgs.items():
        total, active = params(c)
        print(f"{c['name']}: {total:,} parameters" + (f" ({active:,} active per token)" if active != total else ""))
        print("   weights: " + "; ".join(f"{name} {size(total * bits / 8)}" for name, bits in FORMATS))
        per_tok = kv_bytes(c, 1)
        full = kv_bytes(c, c["context"])
        print(f"   key-value cache in 16-bit numbers: {per_tok:,} bytes per token; at {c['context']:,} tokens {size(full)}")
        if c["kv_heads"] != c["heads"]:
            print(f"   with one key-value head per query head ({c['heads']}) the cache would be {c['heads'] // c['kv_heads']} times larger")

    q = cfgs["qwen2.5-0.5b"]
    load = (REC / "load_q8.txt").read_text(encoding="utf-8")
    rec_params = float(re.search(r"model params\s+=\s+([\d.]+) M", load).group(1))
    rec_bpw = float(re.search(r"\(([\d.]+) BPW\)", load).group(1))
    rec_kv = float(re.search(r"llama_kv_cache: size =\s+([\d.]+) MiB \(\s*(\d+) cells", load).group(1))
    cells = int(re.search(r"\(\s*(\d+) cells", load).group(1))
    tied, _ = params(q)
    untied, _ = params(q, separate_output=True)
    print("Check against llama.cpp b13026 (recorded 2026-12-06, Qwen2.5-0.5B-Instruct Q8_0 file):")
    print(f"   parameters: tied output {tied:,}; with a separate output matrix {untied:,} = {untied / 1e6:.2f} M;"
          f" llama.cpp reports {rec_params:.2f} M (the file stores token_embd.weight and output.weight)")
    print(f"   bits per weight of 8-bit blocks: {8 + 16 / 32:.2f}; llama.cpp reports {rec_bpw:.2f}")
    print(f"   cache for {cells:,} tokens: {kv_bytes(q, cells) / MiB:.2f} MiB; llama.cpp allocated {rec_kv:.2f} MiB")
    tl = cfgs["tinylm"]
    print(f"Check against ex8_kvcache.py: tiny model, 64 tokens in 8-byte numbers: {kv_bytes(tl, 64, 8):,} bytes")


if __name__ == "__main__":
    main()
