SEEDS = range(2)
MUTANTS = [
    ("noise: sigma is not sqrt", "alpha(t)*x0 + torch.sqrt(1 - alpha(t)**2)*eps", "alpha(t)*x0 + (1 - alpha(t)**2)*eps"),
    ("noise: signal not shrunk", "return alpha(t)*x0 +", "return x0 +"),
    ("loss: one t for all", "torch.rand(len(x0), 1)", "torch.rand(1, 1).expand(len(x0), 1)"),
    ("loss: guesses the picture", "t) - eps)**2).mean()", "t) - x0)**2).mean()"),
    ("reverse: sign of the score", "score = -eps_guess/", "score = eps_guess/"),
    ("reverse: half of the score", "beta(t)*score)*dt", "0.5*beta(t)*score)*dt"),
    ("reverse: forward drift", "(0.5*beta(t)*x + beta(t)*score)", "(-0.5*beta(t)*x + beta(t)*score)"),
]


def claims(ns):
    r = ns["report"]
    yield "each blob gets its share", abs(ns["share"] - 1 / 6).max() < 0.04 and abs(ns["width"] - 0.35) < 0.05
    yield "mostly clear digits", r["generated"][0] > 0.7
    yield "all classes", r["generated"][1].min() > 12
    yield "as far from training data as real digits", 0.85 < r["generated"][2] / r["real, held out"][2] < 1.2
    yield "formula: lower training loss, higher held-out loss", ns["L_best"] < 0.6 * ns["L_net"] and ns["T_best"] > 1.3 * ns["T_net"]
    yield "formula copies", r["best formula"][2] < 0.05
