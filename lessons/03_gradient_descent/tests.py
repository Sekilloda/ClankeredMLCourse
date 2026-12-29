SEEDS = range(5)
MUTANTS = [
    ("gradient: no 1/n", "return X.T @ (X @ w - y) / len(y)", "return X.T @ (X @ w - y)"),
    ("gradient: sign", "return X.T @ (X @ w - y) / len(y)", "return X.T @ (y - X @ w) / len(y)"),
    ("loop: uphill", "w - eta * gradient(w, X, y)", "w + eta * gradient(w, X, y)"),
    ("loop: always from the start", "w = path[-1]", "w = path[0]"),
    ("limit: 1/lambda", "2 / np.linalg.eigvalsh(X.T @ X / len(X)).max()", "1 / np.linalg.eigvalsh(X.T @ X / len(X)).max()"),
    ("limit: smallest eigenvalue", "len(X)).max()", "len(X)).min()"),
    ("softmax gradient: sign", "(softmax(X @ W) - Y) / len(labels)", "(Y - softmax(X @ W)) / len(labels)"),
    ("softmax gradient: forgets labels", "(softmax(X @ W) - Y) / len(labels)", "softmax(X @ W) / len(labels)"),
]


def claims(ns):
    import numpy as np
    d = {k: np.linalg.norm(p[-1] - ns["w_star"]) for k, p in ns["paths"].items()}
    yield "above the limit it diverges, below it does not", d["1.02 × limit"] > 5 and d["0.9 × limit"] < d["0.1 × limit"]
    p, lam, v = ns["paths"]["0.9 × limit"], *np.linalg.eigh(ns["H"])
    c = (p - ns["w_star"]) @ v; eta = ns["rates"]["0.9 × limit"]
    yield "modes follow (1 - eta lambda)^t", np.allclose(c[30], c[0] * (1 - eta*lam)**30, atol=1e-8)
    s = ns["steps_needed"]
    yield "standardizing speeds it up at least tenfold", s["raw inputs"] > 10 * max(s["standardized"], 1)
    yield "starts at ln 10", np.isclose(ns["history"][0][1], np.log(10))
    yield "beats class averages (about 90%)", ns["val_acc"] > 0.93
    b = ns["batch_curves"]
    yield "smaller batches further for the same work", b["batch of 10"][-1] < b["batch of 100"][-1] < b["batch of 900"][-1]
    r = ns["record"]
    yield "separable: 100% and weights keep growing", ns["separable"] == 1 and r[-1, 1] > r[-6, 1] * 1.05 and np.all(np.diff(r[:, 1]) > 0)
