"""The 1-D convolutional network of chapter 4 (Volume II).

    input           1 channel x 2,048 samples (one standardized segment, 0.17 s at 12 kHz)
    conv 1          8 filters, kernel 64, stride 8      -> 8 x 249     (8 x (1 x 64 + 1) = 520 parameters)
    ReLU, max pool 4                                    -> 8 x 62
    conv 2          16 filters, kernel 8, stride 1      -> 16 x 55     (16 x (8 x 8 + 1) = 1,040 parameters)
    ReLU, global average                                -> 16
    [dropout]
    dense           16 -> 3                             (16 x 3 + 3 = 51 parameters)
    total 1,611 parameters; receptive field of one conv-2 output: 312 samples (26 ms)
"""
import nn


def make(seed, keep=1.0):
    g = nn.Rng(seed)
    layers = [nn.Conv1D(1, 8, 64, 8, g), nn.ReLU(), nn.MaxPool1D(4), nn.Conv1D(8, 16, 8, 1, g), nn.ReLU(), nn.GlobalAvgPool()]
    if keep < 1.0:
        layers.append(nn.Dropout(keep, nn.Rng(seed + 1000)))
    layers.append(nn.Dense(16, 3, g))
    return nn.Net(layers)


def shapes(L=2048):
    """Output lengths by the formula floor((L - K) / stride) + 1 and the pooling floor(L / 4)."""
    l1 = (L - 64) // 8 + 1
    p1 = l1 // 4
    l2 = (p1 - 8) // 1 + 1
    rf = 64 + 8 * (4 * 8 - 1)        # conv-2 output sees 8 pooled = 32 conv-1 outputs, 8 samples apart
    return l1, p1, l2, rf
