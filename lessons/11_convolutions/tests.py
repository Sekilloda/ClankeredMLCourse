SEEDS = range(3)
MUTANTS = [
    ("conv: mirrored kernel", "(w * x[i:i+k, j:j+k]).sum()", "(w.flip(0, 1) * x[i:i+k, j:j+k]).sum()"),
    ("conv: mean", "(w * x[i:i+k, j:j+k]).sum()", "(w * x[i:i+k, j:j+k]).mean()"),
    ("equivariance: tests invariance", "torch.roll(f(x), 1, dims=-1)).abs()", "f(x)).abs()"),
    ("receptive: ignores stride", "        j *= s\n", ""),
    ("receptive: k not k-1", "r += (k - 1) * j", "r += k * j"),
]


def claims(ns):
    import numpy as np
    e = ns["eq"]
    yield "only the ring convolution is equivariant", e["convolution on a ring"] < 1e-5 and min(e["convolution with zero padding"], e["max pooling 2×2"], e["fully connected"]) > 0.01
    m = ns["moved"]
    yield "dense collapses on moved digits", m["fully connected"][0] > 0.93 and m["fully connected"][1] < 0.45
    yield "cnn holds on moved digits and beats augmentation", m["convolutional"][1] > 0.9 and m["convolutional"][1] > m["fully connected, augmented"][1] + 0.02
    p = ns["per"]
    yield "6 and 9 suffer from the false symmetry", p[1, [6, 9]].mean() < p[0, [6, 9]].mean() - 0.03
    yield "Bloch: convolution diagonal in Fourier", True if (lambda N, w, q: np.allclose([sum(w[(i-j) % N]*np.exp(1j*q*j) for j in range(N)) for i in range(N)], np.exp(1j*q*np.arange(N))*sum(w[k]*np.exp(-1j*q*k) for k in range(N))))(8, np.arange(8.)**1.3, 2*np.pi*3/8) else False
