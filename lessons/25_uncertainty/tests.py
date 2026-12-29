SEEDS = range(4)
MUTANTS = [
    ("gp: noise forgotten", "C = K + s2*np.eye(len(y))", "C = K + 1e-6*np.eye(len(y))"),
    ("gp: variance sign", "k_ss - (k_star*np.linalg.solve(C, k_star)).sum(axis=0)", "k_ss + (k_star*np.linalg.solve(C, k_star)).sum(axis=0)"),
    ("combine: disagreement forgotten", "var.mean(axis=0) + mu.var(axis=0)", "var.mean(axis=0)"),
    ("combine: variance of an average", "var.mean(axis=0) + mu.var(axis=0)", "var.mean(axis=0)/len(mu) + mu.var(axis=0)"),
    ("conformal: n instead of n+1", "(len(scores) + 1)*(1 - alpha)", "len(scores)*(1 - alpha)"),
    ("conformal: one too far", "np.sort(scores)[k - 1]", "np.sort(scores)[min(k, len(scores) - 1)]"),
]


def claims(ns):
    c, w, a, b = ns["conf"], ns["width"], ns["centre"], ns["edge"]; z, p, e = c
    yield "conformal coverage about 90% for all", all(0.86 < v < 0.94 for v in c.values())
    yield "widths very different", w[z] > 2 * max(w[p], w[e])
    yield "constant width: too wide in the centre, too narrow at the edges", a[p] > 0.97 and b[p] < 0.86
    yield "own sigma more even", abs(a[e] - b[e]) < abs(a[p] - b[p])
    yield "ensemble too narrow inside, GP fine on average", ns["inside"]["ensemble"] < 0.885 and 0.85 < ns["inside"]["GP"] < 0.94
    yield "ensemble fails on at least one side", min(ns["on_left"]["ensemble"], ns["on_right"]["ensemble"]) < 0.3
    yield "guarantee gone outside", max(ns["shifted"]["constant width"]) < 0.5 and min(ns["shifted"]["own sigma"]) < 0.4
    yield "shift detector", abs(ns["auc_same"] - 0.5) < 0.07 and ns["auc_mild"] > 0.57 and ns["auc_far"] > 0.98
