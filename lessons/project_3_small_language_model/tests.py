SEEDS = range(0, 4, 3)
MUTANTS = [
    ("rotate: only by position, wrong sign mix", "x*angle.sin() + y*angle.cos()", "-x*angle.sin() + y*angle.cos()"),
    ("rotate: pairs not adjacent on output", "dim=-1).flatten(-2)", "dim=-2).flatten(-2)"),
    ("model: not causal", "is_causal=True", "is_causal=False"),
    ("model: start values too large", "nn.init.normal_(m.weight, 0, .02)", "nn.init.normal_(m.weight, 0, .5)"),
]


def claims(ns):
    m, e, r, l = ns["mean"], ns["err"], ns["results"], ns["longer"]
    yield "spread of a hundredth or two", r["baseline"].std(ddof=1) < 0.035
    yield "no norms: several tenths", m["no norms"] > 0.2
    yield "rotary: nearly a tenth better, beyond the noise", -0.16 < m["rotary positions"] < -0.05 and m["rotary positions"] < -3 * e["rotary positions"]
    yield "ReLU and one head: hundredths", abs(m["ReLU"]) < 0.06 and abs(m["one head"]) < 0.08
    yield "learned positions fail beyond 64", l["baseline"][1] > l["baseline"][0] + 1.5
    yield "rotary half right", 0.2 < l["rotary positions"][1] - l["rotary positions"][0] < 0.9
    yield "winner is rotary, better on the test text", ns["winner"] == "rotary positions" and ns["final"][0] < ns["final"][1]
