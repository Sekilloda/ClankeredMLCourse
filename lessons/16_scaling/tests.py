SEEDS = range(2)
MUTANTS = [
    ("fit: floor ignored", "np.log(L - E), 1)", "np.log(L), 1)"),
    ("fit: sign of alpha", "np.exp(intercept), -slope", "np.exp(intercept), slope"),
    ("split: alpha and beta exchanged", "(alpha*A/(beta*B) * (C/6)**beta)**(1/(alpha + beta))", "(beta*B/(alpha*A) * (C/6)**beta)**(1/(alpha + beta))"),
    ("split: factor 6 lost", "return N, C/(6*N)", "return N, C/N"),
    ("sampling: stops one token early", "np.cumsum(p[order]) - p[order]", "np.cumsum(p[order])"),
    ("sampling: not renormalized", "    p = np.where(keep, p, 0.0)\n    return p/p.sum()", "    p = np.where(keep, p, 0.0)\n    return p"),
    ("sampling: keep not in the original order", "keep[order] = before < top_p", "keep[:] = before < top_p"),
]


def claims(ns):
    import numpy as np
    L, T = ns["L"], ns["table"]
    yield "loss falls smoothly", np.all(np.diff(L) < 0)
    yield "gains get smaller", (L[0] - L[2]) / np.log(ns["N"][2] / ns["N"][0]) > (L[4] - L[6]) / np.log(ns["N"][6] / ns["N"][4])
    yield "all floors predict the largest model to about a tenth", np.all(abs(T[:, 3] - L[-1]) < 0.13)
    yield "but disagree far away, with very different exponents", np.ptp(T[:, 4]) > 0.7 and T[0, 1] < 0.12 and T[-1, 1] > 0.28
    yield "fits are about equally good", T[:, 2].max() < 0.07
    yield "published ratios", 50 < ns["ratio"]["original fit (2022)"] < 60 and 17 < ns["ratio"]["fit repeated (2024)"] < 20
    yield "smooth and strict", ns["gain_smooth"] < 3 and ns["gain_strict"] > 20
    s = ns["samples"]["almost zero temperature"]
    yield "in-context gain", ns["gain"] > 3 * ns["gain_err"]
