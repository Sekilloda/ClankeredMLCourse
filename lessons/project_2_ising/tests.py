SEEDS = range(2)
MUTANTS = [
    ("neighbours: one direction", "for shift in (1, -1))", "for shift in (1, 1))"),
    ("neighbours: wrong axes", "for axis in (1, 2)", "for axis in (0, 1)"),
]


def claims(ns):
    import numpy as np
    exact = lambda T: (1 - np.sinh(2/T)**-4)**0.125
    yield "simulation matches Onsager below Tc", all(abs(m - exact(T)) < 0.02 for T, m in zip(ns["Ts"][:4], ns["m_measured"][:4]))
    yield "energy at T=1.5 and 3.5 sensible (exact -1.9510, about -0.63)", abs(ns["e_measured"][0] + 1.951) < 0.01 and -0.75 < ns["e_measured"][-1] < -0.55
    yield "dense about as good as |m|", abs(ns["dense_acc"] - ns["baseline"]) < 0.03 and ns["baseline"] > 0.9
    yield "crossing near Tc", abs(ns["crossing"] - ns["Tc"]) < 0.15
    a = ns["answers"]["dense"]
    yield "dense follows |m|", a["cold, flipped"] > 0.8 and a["cold, two domains"] < 0.4 and a["cold, chessboard"] < 0.2
    c = ns["answers"]["convolutional"]
    yield "conv follows local order", c["cold, two domains"] > 0.4 and c["cold, two domains"] > a["cold, two domains"] + 0.3 and c["cold"] > 0.85
    yield "shuffling hardly changes the energy (-2 m^2)", abs(ns["energy_per_spin"](ns["probes"]["cold, shuffled"]).mean() + 1.66) < 0.06
    yield "conv accuracy similar", ns["accs"]["convolutional"] > ns["accs"]["dense"] - 0.03
    r = ns["answers"]["dense, retrained"]
    yield "retrained dense recognizes two domains", r["cold, two domains"] > 0.6 and r["hot"] < 0.2
