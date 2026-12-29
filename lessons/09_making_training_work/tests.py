SEEDS = range(3)
MUTANTS = [
    ("signal: no ReLU", "h = F.relu(z)", "h = z"),
    ("signal: wrong scale", "gain / m**0.5", "gain / m"),
    ("momentum: old velocity", "v = beta * v + grad\n    return w - eta * v, v", "return w - eta * v, beta * v + grad"),
    ("momentum: averaged", "v = beta * v + grad", "v = beta * v + (1 - beta) * grad"),
    ("adam: no bias correction", "m / (1 - b1**t), s / (1 - b2**t)", "m, s"),
    ("adam: no square root", "(s_hat.sqrt() + eps)", "(s_hat + eps)"),
]


def claims(ns):
    import numpy as np
    f = ns["finals"]
    yield "gain 1.2 dies, 1.7 explodes, sqrt2 survives", f["gain 1.2"] < 1e-2 and f["gain 1.7"] > 100 and 0.05 < f["gain √2 (He)"] < 20
    p, h = ns["plain"], ns["heavy"]
    yield "momentum far faster at kappa 1e4", h[2000] < 1e-6 and p[2000] > 0.5
    yield "momentum rate is sqrt(beta)", abs((h[2500]/h[1500])**(1/1000) - ns["sb"]) < 0.002
    yield "temperature formula within 10%", all(abs(V/T - 1) < 0.1 for V, T in ns["noise_rows"])
    a = ns["deep_acc"]
    yield "plain fails, layer norm far behind, He and batch norm train", a["plain"] < 0.3 and a["layer norm"] < a["batch norm"] - 0.12 and min(a["He initialization"], a["batch norm"]) > 0.8
    c = ns["cosines"]
    yield "layer norm: images become one direction, batch norm keeps them apart", c["layer norm"] > 0.95 and c["batch norm"] < 0.9
    s = {k: ns["rates"][np.argmin(v)] for k, v in ns["scan"].items()}
    yield "best rates differ", s["SGD with momentum"] >= 3 * s["Adam"]
    b = ns["bn"]
    yield "layer norm identical in both modes, batch norm of 2 not", abs(np.subtract(*b["layer norm", 2])) < 1e-3 and abs(np.subtract(*b["batch norm", 2])) > 0.1
