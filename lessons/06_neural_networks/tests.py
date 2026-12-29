SEEDS = range(4)
MUTANTS = [
    ("network: no nonlinearity", "h = relu(x @ W + b)", "h = x @ W + b"),
    ("network: forgets bias", "h = relu(x @ W + b)", "h = relu(x @ W)"),
    ("knots: slopes, not changes", "v = np.diff(slopes, prepend=0.0)", "v = slopes"),
    ("knots: wrong sign of bias", "np.ones((1, len(v))), -knots[:-1]", "np.ones((1, len(v))), knots[:-1]"),
    ("zigzag: wrong fold", "2*relu(x) - 4*relu(x - 0.5)", "2*relu(x) - 2*relu(x - 0.5)"),
    ("zigzag: applied once", "for _ in range(k):\n        x =", "for _ in range(1):\n        x ="),
]


def claims(ns):
    import numpy as np
    a = ns["ring_acc"]
    yield "ring: 1 or 2 units fail, 3 nearly work, 30 work", a[2] < 0.93 and a[3] > 0.93 and a[30] > 0.99
    yield "error within the bound, and falls 4x per doubling", all(e <= 36/8/m**2 + 1e-9 for m, e in zip(ns["ms"], ns["built"])) and abs(ns["built"][-2]/ns["built"][-1] - 4) < 0.1
    yield "hand-built zigzag is exact", np.max(np.abs(ns["exact"] - ns["target"])) < 1e-9
    yield "training does not find the zigzag", ns["search"][16] > 0.15 and ns["search"][64] > 0.08
    yield "good inside, bad and straight outside", ns["inside_error"] < 0.15 and ns["bend"] < 0.03 and np.abs(ns["curve"] - np.sin(4*ns["wide"])).max() > 2
