SEEDS = range(2)
MUTANTS = [
    ("attention: no scaling", " / Q.shape[-1]**0.5\n", "\n"),
    ("attention: softmax over the wrong axis", "w = F.softmax(scores, dim=-1)", "w = F.softmax(scores, dim=-2)"),
    ("attention: mask inverted", "scores.masked_fill(~mask, float(\"-inf\"))\n    w", "scores.masked_fill(mask, float(\"-inf\"))\n    w"),
    ("mask: looks ahead", "torch.tril(torch.ones(T, T, dtype=torch.bool))", "torch.triu(torch.ones(T, T, dtype=torch.bool))"),
    ("mask: not itself", "torch.tril(torch.ones(T, T, dtype=torch.bool))", "torch.tril(torch.ones(T, T, dtype=torch.bool), -1)"),
    ("heads: view without transpose", "[a.view(B, T, self.h, d//self.h).transpose(1, 2) for a in (Q, K, V)]", "[a.view(B, self.h, T, d//self.h) for a in (Q, K, V)]"),
    ("heads: not undone", "y.transpose(1, 2).reshape(B, T, d)", "y.reshape(B, T, d)"),
]


def claims(ns):
    import numpy as np
    raw, sc, r = ns["raw"], ns["scaled"], ns["runs"]
    yield "median gradient collapses without scaling", raw[-1, 0] < 1e-3 and sc[-1, 0] > 0.5
    s = np.polyfit(np.log(ns["dims"][2:]), np.log(raw[2:, 1]), 1)[0]
    yield f"mean falls about like d^-1/2", -0.62 < s < -0.35
    yield "equivariant without mask, not with it", ns["no_mask_error"] < 1e-5 and ns["mask_error"] > 0.05
    yield "one layer fails, two solve", r["one layer"][2] < 0.65 and r["two layers"][2] > 0.985
    yield "without positions most but not all", 0.6 < r["two layers, no positions"][2] < 0.93
    yield "close to the bound", ns["floor"] - 0.02 < r["two layers"][1][-200:].mean() < ns["floor"] + 0.1
    yield "previous-token head", ns["prev"] > 0.4
    yield "copy head", ns["copy"] > 0.25
    yield "cheating model is below the bound", ns["cheat"][-100:].mean() < 0.3 * ns["floor"]
