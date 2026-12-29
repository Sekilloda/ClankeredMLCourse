SEEDS = range(3)
MUTANTS = [
    ("minimize: gradient not cleared", "        x.grad.zero_()\n", ""),
    ("minimize: uphill", "x -= eta * x.grad", "x += eta * x.grad"),
    ("MLP: no first ReLU", "x = F.relu(self.first(x))\n        x = F.relu(self.second(x))", "x = self.first(x)\n        x = self.second(x)"),
    ("MLP: ReLU at the end", "return self.last(x)", "return F.relu(self.last(x))"),
    ("epoch: no step", "        opt.step()\n        losses", "        losses"),
    ("epoch: keeps tensors", "losses.append(loss.item())\n    return np.mean(losses)", "losses.append(loss)\n    return sum(losses)/len(losses)"),
]


def claims(ns):
    import numpy as np
    h = ns["history"]
    yield "training loss ends below validation, best epoch inside", h[-1, 0] < h[-1, 1] - 0.02 and 3 < ns["best_epoch"] < 59
    c = ns["compare"]
    yield "network and trees within 8 points", abs(c["network"] - c["boosted trees"]) < 0.08
    a, b = ns["bug_a"], ns["bug_b"]
    yield "softmax twice: loss above its floor, accuracy similar", a[1][0] > 0.3133 and a[1][0] > a[0][0] + 0.05 and abs(a[0][1] - a[1][1]) < 0.03
    yield "broadcast bug kills the slope", abs(b[0][0] - 3) < 0.01 and abs(b[1][0]) < 0.1
    yield "seed spread is small but not zero", 0.0002 < np.std(ns["finals"]) < 0.01
