SEEDS = range(6)
MUTANTS = [
    ("wilson: no z^2/4n^2", "+ z**2 / (4*n**2))", ")"),
    ("wilson: no denominator", "return (centre - half) / (1 + z**2/n), (centre + half) / (1 + z**2/n)", "return centre - half, centre + half"),
    ("sign test: one-sided", "2 * stats.binom.sf(larger - 1, m, 0.5)", "stats.binom.sf(larger - 1, m, 0.5)"),
    ("sign test: strictly more", "stats.binom.sf(larger - 1, m, 0.5)", "stats.binom.sf(larger, m, 0.5)"),
    ("cv: trains on everything", "fit_predict(X[~out], y[~out], X[out])", "fit_predict(X, y, X[out])"),
    ("cv: trains on the fold", "fit_predict(X[~out], y[~out], X[out])", "fit_predict(X[out], y[out], X[out])"),
    ("auc: ties ignored", " + 0.5 * (sig[:, None] == bkg[None, :])", ""),
    ("auc: reversed", "sig[:, None] > bkg[None, :]", "sig[:, None] < bkg[None, :]"),
]


def claims(ns):
    import numpy as np
    yield "noise study reports about 90%", 0.82 < ns["study_score"] <= 1
    yield "simple interval undercovers near 1, Wilson does not", ns["cover_simple"].min() < 0.75 and ns["cover_wilson"].min() > 0.85
    yield "400/400 gives 99.0%", round(100*ns["wilson"](400, 400)[0], 1) == 99.0
    yield "sign test significant although intervals overlap", ns["sign_test"](ns["a_right"], ns["b_right"]) < 0.01
    yield "selection outside high, inside at chance", np.mean(ns["wrong"]) > 0.8 and abs(np.mean(ns["correct"]) - 0.5) < 0.08
    yield "split by event high, by run near chance", np.mean(ns["by_event"]) > 0.9 and abs(np.mean(ns["by_run"]) - 0.53) < 0.12
    (a1, e1), (a2, e2) = ns["tail"]["A"], ns["tail"]["B"]
    yield "same AUC, very different tail", abs(a1 - a2) < 0.02 and e2 > 4 * e1
    yield "bootstrap matches the true spread (25%)", abs(np.std(ns["boot"]) / np.std(ns["repeat"]) - 1) < 0.25
    yield "quiz 5", round(ns["wilson"](30, 30)[0], 3) == 0.886
