SEEDS = range(3)
MUTANTS = [
    ("efficiency: threshold from gammas", "np.quantile(scores[y == 0], 1 - alpha)", "np.quantile(scores[y == 1], 1 - alpha)"),
    ("efficiency: wrong quantile", "np.quantile(scores[y == 0], 1 - alpha)", "np.quantile(scores[y == 0], alpha)"),
    ("boost: never updates q", "q = 1 / (1 + np.exp(-F))", "q = 0.5"),
    ("boost: replaces instead of adding", "F_new += eta * stump_value(stump, X_new)", "F_new = eta * stump_value(stump, X_new)"),
]


def claims(ns):
    import numpy as np
    e = lambda n, a: ns["efficiency_at"](ns["val_scores"][n], ns["y_val"], a)
    yield "115 duplicates", ns["duplicates"] == 115
    yield "library trees beat logistic regression clearly", e("boosted trees (library)", .05) > e("logistic regression", .05) + 0.1
    yield "our stumps beat logistic regression", e("our boosted stumps", .05) > e("logistic regression", .05)
    yield "alpha matters most", max(ns["importance"], key=ns["importance"].get) == "alpha"
    yield "test: trees beat the cut by far", all(ns["report"]["boosted trees", a][0] > 1.5*ns["report"]["cut on alpha", a][0] for a in (.01, .05))
    yield "selection helps significance several times, stricter looks better", ns["night"][.01] > 3 and ns["night"][.005] > ns["night"][.05]
    yield "about 1300 test hadrons", 1200 < (ns["y_test"] == 0).sum() < 1450
    yield "calibrated within 10 points", np.abs(np.diff(ns["calibration"], axis=1)).max() < 0.12
