SEEDS = range(4)
MUTANTS = [
    ("multiply: own value", "out.grad * b.value, a.value.shape", "out.grad * a.value, a.value.shape"),
    ("multiply: no unbroadcast", "b.grad += unbroadcast(out.grad * a.value, b.value.shape)", "b.grad += (out.grad * a.value)[:1]"),
    ("matmul: transpose missing", "b.grad += a.value.T @ out.grad", "b.grad += (a.value.T @ out.grad) * 2"),
    ("relu: lets all through", "out.grad * (a.value > 0)", "out.grad * 1.0"),
    ("sweep: forwards", "for t in reversed(order):", "for t in order:"),
    ("sweep: no start", "self.grad = np.ones_like(self.value)", "self.grad = np.zeros_like(self.value)"),
    ("loss: sign", "(Q - Y) / n", "(Y - Q) / n"),
    ("loss: no 1/n", "(Q - Y) / n", "(Q - Y)"),
]


def claims(ns):
    import numpy as np
    yield "trains to a good accuracy", ns["val_acc"] > 0.95 and ns["history"][-1] < 0.1
    yield "directional check", np.isclose(ns["predicted"], ns["measured"], rtol=1e-4)
    s = ns["sizes"]; a, b, c = s.values()
    yield "sigmoid vanishes", a[0] / a[-1] < 1e-6
    yield "relu with sqrt2 stays within 1.5 orders", max(b) / min(b) < 40
    yield "relu times 3 explodes", min(c) > 1e4 * max(b)
