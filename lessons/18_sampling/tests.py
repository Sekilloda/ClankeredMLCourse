SEEDS = range(4)
MUTANTS = [
    ("metropolis: sign", "< U(x) - U(new)", "< U(new) - U(x)"),
    ("metropolis: always accept", "< U(x) - U(new)", "< 1e9 + U(x) - U(new)"),
    ("metropolis: one coin for all chains", "np.log(rng.random(len(x))) < U(x) - U(new)", "np.log(rng.random()) + 0*U(x) < (U(x) - U(new)).mean()"),
    ("tau: factor 2 missing", "tau += 2*rho", "tau += rho"),
    ("tau: not normalized", "np.mean(d[:-t]*d[t:])/np.mean(d**2)", "np.mean(d[:-t]*d[t:])"),
    ("langevin: noise eta", "np.sqrt(2*eta)*rng", "np.sqrt(eta)*rng"),
    ("langevin: uphill", "x - eta*grad_U(x)", "x + eta*grad_U(x)"),
]


def claims(ns):
    import numpy as np
    yield "best acceptance in between", 0.12 < ns["rates"][ns["best"]] < 0.45
    yield "both extremes much worse", ns["taus"][0] > 4 * min(ns["taus"]) and ns["taus"][-1] > 2 * min(ns["taus"])
    yield "HMC cheaper", ns["cost"]["HMC"] < 0.4 * ns["cost"]["Metropolis"]
    yield "learned energy: averages agree, density only roughly", 0.89 < ns["overlap"] < 0.95 and np.all(abs(ns["goal"] - ns["model_avg"]) < 0.12 * (1 + abs(ns["goal"])))
    r = ns["report"]
    yield "stuck chain: precise and wrong", abs(r[5.5][0]) > 5 and r[5.5][1] < 0.2 and r[5.5][2] < 60
    yield "near peaks: fine", abs(r[2.0][0]) < 4 * r[2.0][1] and r[2.0][2] > r[5.5][2]
    yield "chains disagree only on the right", np.ptp(ns["ends"][5.5]) > 9 and np.ptp(ns["ends"][2.0]) < 2.5
