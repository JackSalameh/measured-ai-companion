"""ex8_quant: what lower precision stores and loses, on numbers you can inspect.

1. 4,096 weights drawn from N(0, 0.02^2) (seed 8301), a typical scale for a layer of a trained network
   (an assumption of this example, not a measurement), stored five ways:
     float32; float16 (NumPy's IEEE half precision); bfloat16 (the top 16 bits of the float32 pattern,
     rounded to nearest with ties to even); 8-bit and 4-bit blocks: for each block of 32 weights the
     scale s = max|w| / (2^(b-1) - 1) is kept as a float16, and each weight as the integer round(w / s).
   For each: bits per weight, relative root-mean-square error of the weights, and the median relative
   error of the dot product with 200 random input vectors (seed 8302).
2. One block of 8-bit weights printed, to show the integers and the scale.
3. An outlier: the same 4-bit block with one weight 20 times larger; the error of the other 31 weights.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ch07" / "workbench"))
import tfkit as tf  # noqa: E402

BLOCK = 32


def to_bfloat16(x):
    """Round float32 values to bfloat16 (round to nearest, ties to even) and return them as float32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return (((u + rounding) >> 16) << 16).astype(np.uint32).view(np.float32)


def block_quant(w, bits):
    """Symmetric block quantization; returns the dequantized weights and the integers and scales."""
    qmax = 2 ** (bits - 1) - 1
    blocks = w.reshape(-1, BLOCK)
    s = (np.max(np.abs(blocks), axis=1) / qmax).astype(np.float16).astype(np.float64)
    q = np.clip(np.round(blocks / s[:, None]), -qmax, qmax)
    return (q * s[:, None]).reshape(w.shape), q, s


def rel(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def main():
    g = tf.Rng(8301)
    w = tf.normals(g, (4096,), 0.02)
    X = tf.normals(tf.Rng(8302), (200, 4096), 1.0)
    exact = X @ w
    rows = [("float32", 32, w.astype(np.float32).astype(np.float64)),
            ("float16", 16, w.astype(np.float16).astype(np.float64)),
            ("bfloat16", 16, to_bfloat16(w).astype(np.float64)),
            ("8-bit blocks", 8 + 16 / BLOCK, block_quant(w, 8)[0]),
            ("4-bit blocks", 4 + 16 / BLOCK, block_quant(w, 4)[0])]
    print("ex8_quant  4,096 weights from N(0, 0.02^2) (seed 8301); 200 input vectors (seed 8302)")
    print("   format          bits/weight   weight error (relative RMS)   dot-product error (median relative, 200 inputs)")
    for name, bits, wq in rows:
        print(f"   {name:<15} {bits:6.2f}        {rel(wq, w):10.2e}                    {float(np.median(np.abs(X @ wq - exact) / np.abs(exact))):10.2e}")
    _, q, s = block_quant(w, 8)
    print(f"2  first 8-bit block: scale {s[0]:.6e} (stored as float16); first eight integers {q[0, :8].astype(int).tolist()}")
    print(f"   first weight {w[0]:.6f} -> {int(q[0, 0])} x {s[0]:.6e} = {q[0, 0] * s[0]:.6f}")
    blk = w[:BLOCK].copy()
    plain = rel(block_quant(blk, 4)[0][1:], blk[1:])
    blk[0] = 20 * np.max(np.abs(blk))
    spoiled = rel(block_quant(blk, 4)[0][1:], blk[1:])
    print(f"3  4-bit block, error of the other 31 weights: {plain:.3f} without the outlier, {spoiled:.3f} with one weight"
          " 20 times the largest")


if __name__ == "__main__":
    main()
