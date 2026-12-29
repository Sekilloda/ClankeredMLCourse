SEEDS = range(6)
MUTANTS = [
    ("bias: from single fits", "np.mean((average_fit - f)**2)", "np.mean((fits - f)**2)"),
    ("variance: over points", "np.mean(fits.var(axis=0))", "np.mean(fits.var(axis=1))"),
    ("ridge: missing n", "n * lam * np.eye(d)", "lam * np.eye(d)"),
    ("ridge: no penalty", "Phi.T @ Phi + n * lam * np.eye(d)", "Phi.T @ Phi + 1e-9 * np.eye(d)"),
    ("factor: inverted", "return eig / (eig + lam)", "return lam / (eig + lam)"),
    ("factor: remaining, not covered", "return 1 - (1 - eta * eig)**steps", "return (1 - eta * eig)**steps"),
]


def claims(ns):
    import numpy as np
    tr, nw = np.array(ns["train_err"]), np.array(ns["new_err"])
    yield "training error never rises", np.all(np.diff(tr) < 1e-9)
    yield "new error has its best in between and explodes", 2 <= nw.argmin() <= 8 and nw[15] > 5 * nw.min() and nw[0] > 1.5 * nw.min()
    total = ns["bias2"] + ns["variance"] + 0.09
    yield "decomposition matches the measured error", np.allclose(total[:9], ns["measured"][:9], rtol=0.06)
    yield "ridge tames degree 15", ns["ridge_new"].min() < nw[15] / 3
    # optimism 2 sigma^2 d/n, second route
    r = np.random.default_rng(5); P = r.normal(size=(30, 6)); H = P @ np.linalg.pinv(P); e, e2 = r.normal(size=(2, 40000, 30))
    a, b = np.mean((e - e @ H)**2), np.mean((e2 - e @ H)**2)
    yield "optimism formula", np.isclose(a, 1 - 6/30, atol=0.01) and np.isclose(b, 1 + 6/30, atol=0.01)
    yield "early stopping about as good as ridge", min(ns["gd_new"]) < 1.25 * ns["ridge_new"].min()
    rows = np.array(ns["class_rows"])
    yield "classifier: penalty lowers the loss, accuracy hardly moves", rows[1:, 0].min() < rows[0, 0] * 0.97 and np.ptp(rows[:, 1]) < 0.045
    yield "classifier: too much penalty underconfident, none overconfident", rows[0, 2] > rows[0, 1] and rows[-1, 2] < rows[-1, 1] - 0.1
    yield "lowest loss near where confidence meets accuracy", abs(rows[rows[:, 0].argmin(), 2] - rows[rows[:, 0].argmin(), 1]) < 0.07
    yield "ridge not better than the best degree", ns["ridge_new"].min() > nw.min() * 0.95
    yield "extrapolation fails", ns["outside"] > 1
