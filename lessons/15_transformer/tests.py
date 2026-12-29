SEEDS = range(2)
MUTANTS = [
    ("block: no residual", "x = x + self.att(self.norm1(x))\n        x = x", "x = self.att(self.norm1(x))\n        x = x"),
    ("block: norm forgotten", "x = x + self.mlp(self.norm2(x))\n        return x", "x = x + self.mlp(x)\n        return x"),
    ("model: no positions", "x = self.tok(idx) + self.pos(torch.arange(T))", "x = self.tok(idx)"),
    ("loss: not shifted", "F.cross_entropy(scores.flatten(0, 1), tokens[:, 1:].flatten())", "F.cross_entropy(scores.flatten(0, 1), tokens[:, :-1].flatten())"),
    ("generate: no cropping", "model(idx[:, -model.T_max:])[:, -1]", "model(idx)[:, -1]"),
    ("generate: wrong position", "model(idx[:, -model.T_max:])[:, -1]", "model(idx[:, -model.T_max:])[:, 0]"),
]


def claims(ns):
    a, u, ks = ns["abl"], ns["used"], ns["ks"]
    yield "beats the table and the MLP", ns["val_bits"] < 2.30
    yield "but not by a mile, and there is a gap", ns["val_bits"] > 2.05 and ns["val_bits"] - ns["tr_bits"] > 0.12
    yield "no residuals: only letter frequencies", abs(a["no residuals"] - ns["unigram"]) < 0.08
    yield "every part costs something", min(a[k] for k in a if k != "complete") > a["complete"] + 0.08
    yield "others cost tenths", max(a[k] for k in a if k not in ("complete", "no residuals")) < a["complete"] + 0.8
    yield "8 characters give most of it, the rest 0.1 to 0.2 bits", 0.05 < u[ks.index(8)] - u[-1] < 0.25 and u[0] > 6.02
