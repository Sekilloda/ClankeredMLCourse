MUTANTS = [
    ("squared: missing 1/2", "return r**2 / 2", "return r**2"),
    ("absolute: no absolute value", "return np.abs(r)", "return r"),
    ("softmax: wrong sign", "np.exp(-shifted / (2 * T))", "np.exp(shifted / (2 * T))"),
    ("softmax: missing 2", "np.exp(-shifted / (2 * T))", "np.exp(-shifted / T)"),
    ("softmax: no shift, underflow", "shifted = d2 - d2.min(axis=1, keepdims=True)", "shifted = d2"),
    ("softmax: normalized over images", "weights.sum(axis=1, keepdims=True)", "weights.sum(axis=0, keepdims=True)"),
    ("cross-entropy: sign", "return -np.mean(np.log(q_true))", "return np.mean(np.log(q_true))"),
    ("cross-entropy: whole columns", "q_true = q[np.arange(len(true)), true]", "q_true = q[:, true]"),
    ("cross-entropy: most likely, not true", "q_true = q[np.arange(len(true)), true]", "q_true = q.max(axis=1)"),
    ("fraction: ratio not odds", "(new / (1 - new)) / (old / (1 - old))", "new / old"),
    ("fraction: forgets old", "(new / (1 - new)) / (old / (1 - old))", "(new / (1 - new))"),
    ("fraction: forgets to convert back", "return odds / (1 + odds)", "return odds"),
]


def claims(ns):
    import numpy as np
    e = ns["line_errors"]
    yield "squared-loss line at least twice as far off", e["squared loss"] > 2 * e["absolute loss"]
    yield "squared loss gives the mean lifetime", abs(ns["best_squared"] - 1) < 0.02
    yield "absolute loss gives the half-life", abs(ns["best_absolute"] - np.log(2)) < 0.02
    yield "almost no data at the fitted centre", np.mean(np.abs(ns["two_peaks"] - ns["mu"]) < 1) < 0.005
    # second route for the identity cross-entropy = entropy + KL, and for the ML Gaussian being the KL minimizer
    g = np.linspace(-9, 9, 20001); dx = g[1] - g[0]
    N = lambda m, s: np.exp(-(g - m)**2/(2*s*s)) / np.sqrt(2*np.pi*s*s)
    p = (N(-3, .6) + N(3, .6)) / 2; pp = np.maximum(p, 1e-300)
    ce = lambda q: -np.sum(p*np.log(q))*dx
    kl = lambda q: np.sum(p*np.log(pp/q))*dx
    q0 = N(0, np.sqrt(9.36))
    yield "cross-entropy = entropy + KL (numerically)", np.isclose(ce(q0), -np.sum(p*np.log(pp))*dx + kl(q0))
    yield "moment-matched Gaussian minimizes KL", all(kl(q0) < kl(N(m, s)) for m, s in [(.1, 3.06), (-.1, 3.06), (0, 2.9), (0, 3.2)])
    # trial free energy identity on a random 6-state system
    r = np.random.default_rng(1); E, T = r.normal(size=6), 0.7
    Z = np.exp(-E/T).sum(); b = np.exp(-E/T)/Z; t = r.dirichlet(np.ones(6))
    yield "free energy identity", np.isclose((t*E).sum() + T*(t*np.log(t)).sum(), -T*np.log(Z) + T*(t*np.log(t/b)).sum())
    yield "accuracy does not depend on T", np.ptp(ns["val_acc"]) == 0
    yield "best T several times the pixel variance", ns["T_best"] > 3 * ns["T_pixel"]
    yield "pixel variance: much worse loss", ns["ce_pixel"] > 2 * ns["val_ce"].min()
    (c1, a1, l1), (c2, a2, l2) = ns["summary"]
    yield "pixel variance: nearly certain, right clearly less often", c1 > 0.97 and c1 - a1 > 0.04
    yield "best T: confidence matches accuracy (5 points)", abs(c2 - a2) < 0.05
    yield "best T: says about 90%, right about 90%", 0.86 < c2 < 0.94 and 0.86 < a2 < 0.94
    yield "test cross-entropy lower at best T", l2 < l1 / 2
    tr, co, bg = ns["physics"]["as trained"], ns["physics"]["corrected"], ns["physics"]["always background"]
    yield "as trained: finds most signal, 3 of 4 flagged are background", tr[1] > 0.8 and 0.22 < tr[2] < 0.28
    yield "as trained: states about 26%", abs(ns["q_trained"].mean() - 0.26) < 0.01
    yield "corrected: right on average", abs(ns["q_corrected"].mean() - ns["is_signal"].mean()) < 0.004
    yield "corrected: about one point above always-background", 0.007 < co[0] - bg[0] < 0.018
    yield "corrected: misses about two thirds, mostly pure", 0.60 < 1 - co[1] < 0.70 and co[2] > 0.6
    acc = np.mean(ns["flagged"] == ns["is_signal"])
    yield "cost threshold: most signal, accuracy below always-background", ns["rare_eff"] > 0.6 and acc < bg[0]
    (k0, s0), (k1, s1), (k2, s2) = ns["shifted"]
    yield "shift: confidence falls a little, accuracy collapses", k0 - k1 < 0.25 and s1 < 0.45 and k1 > s1 + 0.3 and k2 > s2 + 0.4
    # quiz 1: variance ratio of median and mean
    z = np.random.default_rng(2).normal(size=(20000, 201))
    yield "median variance is pi/2 times that of the mean", abs(np.median(z, axis=1).var() / z.mean(axis=1).var() / (np.pi/2) - 1) < 0.05
