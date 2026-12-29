SEEDS = range(2)
MUTANTS = [
    ("sft: targets not shifted", "F.cross_entropy(scores[M], X[:, 1:][M])", "F.cross_entropy(scores[M], X[:, :-1][M])"),
    ("sft: mask ignored", "F.cross_entropy(scores[M], X[:, 1:][M])", "F.cross_entropy(scores.flatten(0, 1), X[:, 1:].flatten())"),
    ("lora: original layer dropped", "return self.layer(x) + (x @ self.A.T) @ self.B.T", "return (x @ self.A.T) @ self.B.T"),
    ("lora: sign", "return self.layer(x) + (x @ self.A.T) @ self.B.T", "return self.layer(x) - (x @ self.A.T) @ self.B.T"),
    ("dpo: winner and loser swapped", "margin = (new_w - old_w) - (new_l - old_l)", "margin = (new_l - old_l) - (new_w - old_w)"),
    ("dpo: old model ignored", "margin = (new_w - old_w) - (new_l - old_l)", "margin = new_w - new_l"),
    ("dpo: beta ignored", "F.logsigmoid(beta*margin)", "F.logsigmoid(margin)"),
]


def claims(ns):
    c, f, t = ns["curves"], ns["forgot"], ns["track"]
    yield "pretraining helps a lot", c["pretrained"][-1] > 0.3 and c["random start"][-1] < 0.08
    yield "LoRA comes close", c["LoRA"][-1] > 0.55 * c["pretrained"][-1] and ns["n_small"] < 0.08 * ns["n_all"]
    yield "forgetting", f["pretrained"] > 6.1 and f["LoRA"] > 4 and f["LoRA"] < f["pretrained"]
    yield "beta = 1: livelier, still fine", t[1.0][-1][0] > 1.8 * t[1.0][0][0] and t[1.0][-1][1] < f["before"] + 0.06
    yield "beta = 0.1: hacked", t[0.1][-1][0] > 2.5 * t[1.0][-1][0] and t[0.1][-1][1] > f["before"] + 0.3
    q = ns["q_loss"]
    yield "quantization", q[-1] - f["before"] < 0.01 and q[2] - f["before"] < 0.08 and q[0] > f["before"] + 0.8
    yield "about a hundred comparisons", 70 < len(ns["W"]) < 260
