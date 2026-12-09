"""An independent implementation of one transformer block in plain Python lists (no NumPy, no code shared
with tfkit.py). Used by WB2.7-b to check tfkit's forward pass. Weights are passed in as nested lists."""
import math


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def add_bias(A, b):
    return [[a + bb for a, bb in zip(row, b)] for row in A]


def add(A, B):
    return [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(A, B)]


def norm_rows(A, gain, bias, eps=1e-5):
    out = []
    for row in A:
        n = len(row)
        mu = math.fsum(row) / n
        var = math.fsum((x - mu) ** 2 for x in row) / n
        out.append([g * (x - mu) / math.sqrt(var + eps) + b for x, g, b in zip(row, gain, bias)])
    return out


def self_attention(X, w, h, causal):
    d = len(X[0])
    dk = d // h
    Q = add_bias(matmul(X, w["Wq"]), w["bq"])
    K = add_bias(matmul(X, w["Wk"]), w["bk"])
    V = add_bias(matmul(X, w["Wv"]), w["bv"])
    n = len(X)
    cat = [[0.0] * d for _ in range(n)]
    for head in range(h):
        lo = head * dk
        for i in range(n):
            js = range(i + 1) if causal else range(n)
            s = [math.fsum(Q[i][lo + c] * K[j][lo + c] for c in range(dk)) / math.sqrt(dk) for j in js]
            top = max(s)
            e = [math.exp(x - top) for x in s]
            z = math.fsum(e)
            for c in range(dk):
                cat[i][lo + c] = math.fsum(e[t] / z * V[j][lo + c] for t, j in enumerate(js))
    return add_bias(matmul(cat, w["Wo"]), w["bo"])


def feed_forward(X, w):
    H = [[max(0.0, x) for x in row] for row in add_bias(matmul(X, w["W1"]), w["b1"])]
    return add_bias(matmul(H, w["W2"]), w["b2"])


def block(X, w, h, causal=False, post_ln=True):
    if post_ln:
        Y = norm_rows(add(X, self_attention(X, w, h, causal)), w["g1"], w["n1"])
        return norm_rows(add(Y, feed_forward(Y, w)), w["g2"], w["n2"])
    Y = add(X, self_attention(norm_rows(X, w["g1"], w["n1"]), w, h, causal))
    return add(Y, feed_forward(norm_rows(Y, w["g2"], w["n2"]), w))
