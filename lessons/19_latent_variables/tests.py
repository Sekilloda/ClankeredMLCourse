SEEDS = range(3)
MUTANTS = [
    ("em: old means in the width", "(r*(x[:, None] - new_mu)**2).sum(axis=0)/R", "(r*(x[:, None] - mu)**2).sum(axis=0)/R"),
    ("em: weights not normalized", "new_mu = (r*x[:, None]).sum(axis=0)/R", "new_mu = (r*x[:, None]).sum(axis=0)/len(x)"),
    ("em: variance instead of width", "new_sig = np.sqrt((r*(x[:, None] - new_mu)**2).sum(axis=0)/R)", "new_sig = (r*(x[:, None] - new_mu)**2).sum(axis=0)/R"),
    ("vae: logvar used as log sigma", "torch.exp(0.5*logvar)*torch.randn_like(mu)", "torch.exp(logvar)*torch.randn_like(mu)"),
    ("vae: no noise", "z = mu + torch.exp(0.5*logvar)*torch.randn_like(mu)", "z = mu"),
    ("vae: KL sign", "0.5*(mu**2 + logvar.exp() - 1 - logvar)", "0.5*(mu**2 + logvar.exp() - 1 + logvar)"),
    ("logmeanexp: no division", " - np.log(logw.shape[0])\n", "\n"),
    ("logmeanexp: naive", "torch.logsumexp(logw, dim=0) - np.log(logw.shape[0])", "torch.log(torch.exp(logw).mean(dim=0))"),
]


def claims(ns):
    qp, pq = ns["best_qp"], ns["best_pq"]
    yield "KL directions", abs(abs(qp[0]) - 2) < .1 and qp[1] < .75 and abs(pq[0] + .4) < .1 and pq[1] > 1.9
    F, ll = ns["F_test"], ns["ll"]
    yield "VAE beats independent pixels, 16 beats 2", F[2] < ns["base"] - 70 and F[16] < F[2] - 35
    yield "bound above the likelihood", F[2] > ll[2].mean() + 2 and F[16] > ll[16].mean() + 2
    yield "blank image looks typical", 0.15 < ns["frac"] < 0.95
    yield "shuffled is recognized", ns["noise"].mean() > 5 * ll[16].mean()
