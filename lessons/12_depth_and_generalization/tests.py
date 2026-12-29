SEEDS = range(2)
MUTANTS = [
    ("block: no skip", "return h + self.second(", "return self.second("),
    ("block: normalizes the skip", "return h + self.second(", "return self.norm(h) + self.second("),
    ("min norm: least squares of ridge", "np.linalg.solve(Phi @ Phi.T, y)", "np.linalg.solve(Phi @ Phi.T + np.eye(len(y)), y)"),
    ("dropout: no rescaling", "(rng.random(X.shape) > p) / (1 - p)", "(rng.random(X.shape) > p) / 1"),
]


def claims(ns):
    import numpy as np
    d = ns["depth_acc"]
    yield "82 residual layers train, plain ones do not", d[40][1] > 0.9 and d[40][0] < 0.6 and d[2][0] > 0.9
    m = ns["memo"]
    yield "memorizes shuffled labels, generalizes only on true ones", m["shuffled labels"][0] > 0.98 and m["shuffled labels"][1] < 0.25 and m["true labels"][1] > 0.95
    e, N = ns["dd"][:, 1], list(ns["Ns"])
    yield "peak at N = n, second descent at least as good", e.argmax() in (N.index(90), N.index(100), N.index(110)) and e[-1] < 1.1*e[:6].min() and e.max() > 5*e[-1]
    yield "ridge removes the peak", ns["dd_ridge"][:, 1].max() < e.max()/4
    l = ns["lazy"]
    yield "wide networks move less and match the linear theory", l[20][0] > l[300][0] > l[5000][0] and l[5000][1] < 0.05 and l[20][1] > 2*l[5000][1]
    r, n = ns["more"], list(ns["ns"])
    yield "more data can hurt", r[n.index(100)] > 2*r[n.index(40)] and r[-1] < r[n.index(40)]
    c = ns["curve"][:, 1]
    yield "noisy labels: rises then falls", c.max() > c[-1] + 0.08 and c.argmax() < 40
