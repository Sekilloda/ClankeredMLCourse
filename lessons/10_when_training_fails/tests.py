SEEDS = range(3)
MUTANTS = [
    ("start: on one example", "p.loss_fn(p.model(p.X[:200]), p.y[:200]).item()\n\ndef", "p.loss_fn(p.model(p.X[:200]), p.y[:200]).item() * 200\n\ndef"),
    ("memorize: never steps", "p.opt.zero_grad(); loss.backward(); p.opt.step()\n    return p.loss_fn(p.model(x), y).item()", "p.opt.zero_grad(); loss.backward()\n    return p.loss_fn(p.model(x), y).item()"),
    ("flow: no copy", "W.detach().clone() for W in matrices", "W.detach() for W in matrices"),
    ("flow: no step", ".backward(); p.opt.step()\n    return [(W", ".backward()\n    return [(W"),
]


def claims(ns):
    import numpy as np
    c = ns["cards"]; h = c["healthy"]
    bad = lambda v, t: not np.isfinite(v) or v > t
    yield "healthy card", h["memorize"] < 0.01 and h["acc"] > 0.94 and 1e-4 < h["first"][1] < 0.05
    yield "A: normal start, no memorizing, huge change", abs(c["A"]["start"] - 2.3) < 0.1 and bad(c["A"]["memorize"], 1) and c["A"]["last"][1] > 0.5
    yield "B: machinery fine, validation above ln 10", c["B"]["memorize"] < 0.02 and c["B"]["val"] > 2.303 and c["B"]["acc"] < 0.2
    yield "C: enormous starting loss", c["C"]["start"] > 50
    yield "D: normal start, no memorizing, first layer starved", c["D"]["start"] < 2.8 and c["D"]["memorize"] > 1 and c["D"]["first"][0] < 1e-6 * c["D"]["last"][0]
    yield "E: gradients but zero change", c["E"]["first"][0] > 1e-5 and c["E"]["first"][1] == 0 == c["E"]["last"][1] and c["E"]["memorize"] > 1
    yield "F: training perfect, validation bad", c["F"]["memorize"] < 0.01 and c["F"]["train"] < 0.1 and c["F"]["acc"] < 0.6
    d = ns["hidden"]
    yield "stamp: all pass, many errors without it", abs(d["start"] - 2.3) < 0.1 and d["memorize"] < 0.02 and d["acc"] > 0.96 and d["without"] < d["acc"] - 0.06
