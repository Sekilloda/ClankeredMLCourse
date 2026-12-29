SEEDS = range(3)
MUTANTS = [
    ("ratio: numbers ignored", "np.log(d/(1 - d)) - np.log(n1/n0)", "np.log(d/(1 - d))"),
    ("ratio: upside down", "np.log(d/(1 - d)) - np.log(n1/n0)", "np.log((1 - d)/d) + np.log(n1/n0)"),
    ("loss: theta and x do not belong together", "(simulate(tau, f))), cell(tau, f))", "(simulate(tau, f))), cell(*draw_prior(B)))"),
    ("loss: data not prepared", "net(prepare(simulate(tau, f)))", "net(simulate(tau, f))"),
    ("coverage: counts the less probable cells", "Q > q_true[:, None]", "Q < q_true[:, None]"),
    ("coverage: number of cells instead of probability", "np.where(Q > q_true[:, None], Q, 0).sum(axis=1)", "(Q > q_true[:, None]).mean(axis=1)"),
]


def claims(ns):
    a = ns["at90"]
    yield "network close to the exact posterior: 1 to 3 %", ns["kl"] < 0.035 * ns["prior_kl"] and ns["prior_kl"] > 1.2
    yield "coverage right", abs(a["simulator correct"] - 0.9) < 0.03 and abs(ns["cov"]["simulator correct"][9] - 0.5) < 0.05
    yield "narrow posterior is caught", a["posterior made too narrow"] < 0.8
    yield "wrong simulator: bad coverage, not wider", ns["bad90"] < 0.75 and ns["entropy"](ns["Q_bad"]) < ns["entropy"](ns["Q_ok"]) + 0.25
    yield "predictive check sees it", max(map(abs, ns["pull_ok"])) < 4 and max(map(abs, ns["pull_bad"])) > 6
