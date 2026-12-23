"""Checks for lesson 1, used by tools/build_lesson.py.

MUTANTS: deliberate mistakes in the solutions. Each must be caught by a check cell in the notebook.
claims(ns): the statements the text makes about the results. Run for several random seeds.
"""

MUTANTS = [
    ("distance: wrong sign",           "a2 + b2 - 2 * A @ B.T", "a2 + b2 + 2 * A @ B.T"),
    ("distance: forgot factor 2",      "a2 + b2 - 2 * A @ B.T", "a2 + b2 - A @ B.T"),
    ("distance: transposed",           "return a2 + b2 - 2 * A @ B.T", "return (a2 + b2 - 2 * A @ B.T).T"),
    ("neighbour: farthest",            "closest = np.argmin(d2, axis=1)", "closest = np.argmax(d2, axis=1)"),
    ("neighbour: wrong axis",          "closest = np.argmin(d2, axis=1)", "closest = np.argmin(d2, axis=0)"),
    ("neighbour: position, not label", "return known_labels[closest]", "return closest"),
    ("error bar: no square root",      "np.sqrt(p * (1 - p) / n)", "p * (1 - p) / n"),
    ("error bar: no 1/n",              "np.sqrt(p * (1 - p) / n)", "np.sqrt(p * (1 - p))"),
    ("means: sum, not mean",           "== c].mean(axis=0) for", "== c].sum(axis=0) for"),
    ("means: ignores the label",       "some_images[some_labels == c].mean(axis=0) for", "some_images.mean(axis=0) for"),
]


def claims(ns):
    import numpy as np
    r, ks = ns["results"], ns["k_scores"][:, 0]
    nn, cm = np.array(ns["curves"]["nearest neighbour"])[:, 0], np.array(ns["curves"]["class means"])[:, 0]
    s0, s1, s2 = [s[0] for s in ns["shift_scores"]]
    yield "lookup table: 100% on training images", r["lookup table, on its training images"] == 100
    yield "lookup table: near chance on new images", 5 < r["lookup table, on new images"] < 16
    yield "nearest neighbour: 100% on training images", r["nearest neighbour, on its training images"] == 100
    yield "nearest neighbour: about 98% on new images", 96.5 <= r["nearest neighbour, on new images"] <= 100
    yield "shuffled: 100% on training images", r["shuffled labels, on its training images"] == 100
    yield "shuffled: near chance on new images", 5 < r["shuffled labels, on new images"] < 16
    if ns["p_nn"] < 1:   # the text says the formula is not valid at exactly 100%
        yield "error-bar formula matches simulation (10%)", abs(np.std(ns["scores"]) / np.sqrt(ns["p_nn"]*(1-ns["p_nn"])/50) - 1) < 0.1
    (_, nn_new), (cm_train, cm_new) = ns["true_scores"].values()
    nn_sh, cm_sh = ns["shuffled_scores"].values()
    yield "class means: worse on new images", cm_new < nn_new - 0.03
    yield "class means: training close to new (6 points)", abs(cm_train - cm_new) < 0.06
    yield "class means: low training score on noise", cm_sh[:, 0].max() < 0.25
    yield "shuffles average to 10% (4 standard errors)", all(abs(s[:, 1].mean() - 0.1) < 4 * s[:, 1].std() / 10 + 0.003 for s in (nn_sh, cm_sh))
    yield "class means: spread over shuffles is several times 1.5%", cm_sh[:, 1].std() > 0.04
    yield "blanking a column barely matters", s0 - ns["crop_score"] < 0.03
    yield "learning curves start equal", np.isclose(nn[0], cm[0])
    yield "class means level off (last doubling < 2 points)", cm[-1] - cm[-2] < 2
    yield "nearest neighbour ends clearly higher", nn[-1] - cm[-1] > 4
    yield "large k clearly worse", ks[0] - ks[-1] > 0.1
    yield "small k differ by about the error bars (k=1,3)", abs(ks[0] - ks[1]) < 2 * ns["k_scores"][:2, 1].max() + 0.0026
    yield "best random guesser looks clearly above chance", ns["guesser_scores"].max() > 0.13
    if ks.max() < 1:
        yield "test and validation agree (3 sigma)", abs(ns["p_test"] - ks.max()) < 3 * np.hypot(ns["se_test"], ns["k_scores"][ks.argmax(), 1])
    yield "test about 98%", 0.965 <= ns["p_test"] <= 1
    yield "one pixel costs about a third", 0.25 < s0 - s1 < 0.45
    yield "two pixels: near chance", s2 < 0.21
