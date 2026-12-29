SEEDS = range(3)
MUTANTS = [
    ("sets: padding counted", "(self.phi(x)*mask[:, :, None]).sum(dim=1)", "self.phi(x).sum(dim=1)"),
    ("sets: mask before phi", "(self.phi(x)*mask[:, :, None]).sum(dim=1)", "self.phi(x*mask[:, :, None]).sum(dim=1)"),
    ("minkowski: Euclidean", "[1., -1., -1., -1.]", "[1., 1., 1., 1.]"),
    ("minkowski: energy last", "[1., -1., -1., -1.]", "[-1., -1., -1., 1.]"),
    ("messages: h_i twice", "h[:, None].expand(-1, n, -1, -1)", "h[:, :, None].expand(-1, -1, n, -1)"),
    ("messages: sum over i", "(self.phi(pairs)*off).sum(dim=2)", "(self.phi(pairs)*off).sum(dim=1)"),
    ("messages: j = i included", "(self.phi(pairs)*off).sum(dim=2)", "self.phi(pairs).sum(dim=2)"),
]


def claims(ns):
    t = ns["table"]; g, d, m = "invariant graph", "deep sets", "MLP on 16 numbers"
    yield "graph good with few events, others nearly nothing", t[g, 3000][0] > 0.83 and max(t[d, 3000][0], t[m, 3000][0]) < 0.6
    yield "graph nearly as good as it gets", t[g, 100000][0] - t[g, 3000][0] < 0.045
    yield "others far behind with many", max(t[d, 100000][0], t[m, 100000][0]) < t[g, 100000][0] - 0.12
    yield "boost changes nothing for the graph", abs(t[g, 100000][0] - t[g, 100000][1]) < 0.003
    yield "wrong symmetry", abs(ns["wrong"]["invariant graph"] - 0.5) < 0.03 and ns["wrong"]["deep sets"] > 0.6
