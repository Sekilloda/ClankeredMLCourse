SEEDS = range(2)
MUTANTS = [
    ("loss: time runs the wrong way", "x_t = (1 - t)*x0 + t*x1", "x_t = (1 - t)*x1 + t*x0"),
    ("loss: velocity backwards", "- (x1 - x0))**2).mean()", "- (x0 - x1))**2).mean()"),
    ("loss: one t for all", "torch.rand(len(x1), 1)", "torch.rand(1, 1).expand(len(x1), 1)"),
    ("solve: time at the end of the piece", "torch.full((len(x), 1), i/steps))/steps", "torch.full((len(x), 1), (i + 1)/steps))/steps"),
    ("solve: not divided", "torch.full((len(x), 1), i/steps))/steps", "torch.full((len(x), 1), i/steps))"),
    ("guidance: starts from the label", "return free + w*(net(x, t, c) - free)", "return net(x, t, c) + w*(net(x, t, c) - free)"),
]


def claims(ns):
    o, r = ns["outside"], ns["results"]
    yield "one step lands in the centre", o[1] > 0.99 and ns["centre_dist"] < 0.3
    yield "50 steps do well, about one in a hundred between", 0.004 < o[50] < 0.025 and 0.003 < o[200] < 0.02
    yield "few steps are bad", o[4] > 3 * o[50]
    yield "w = 0 is chance, w = 1 nearly always right", 0.04 < r[0][0] < 0.2 and r[1][0] > 0.93 and r[2][0] > 0.985
    yield "w = 2 has less variety than 1, and 1 less than real", r[2][1] < r[1][1] < ns["real_variety"]
    yield "large w leaves the range", r[10][2] > 3 * r[1][2] and r[10][2] > 0.1 and r[10][1] > r[2][1]
