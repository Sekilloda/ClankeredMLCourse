SEEDS = range(3)
MUTANTS = [
    ("coupling: sign of the determinant", "return b*torch.exp(s) + t, s[:, 0]", "return b*torch.exp(s) + t, -s[:, 0]"),
    ("coupling: inverse in the wrong order", "return (b - t)*torch.exp(-s), -s[:, 0]", "return b*torch.exp(-s) - t, -s[:, 0]"),
    ("flow: determinants overwritten", "total = total + ld\n", "total = ld\n"),
    ("flow: 2 pi missing", " - 0.5*(z**2).sum(dim=1) - np.log(2*np.pi)\n", " - 0.5*(z**2).sum(dim=1)\n"),
    ("chain: rejected steps not counted", "            here = i\n        visited.append(here)", "            here = i\n            visited.append(here)"),
    ("chain: compares with the previous proposal", "logw[i] - logw[here]", "logw[i] - logw[i-1]"),
]


def claims(ns):
    q, c, left, lnZ = ns["quality"], ns["chain_report"], ns["left"], ns["lnZ"]
    yield "bent nearly perfect, blobs worse", q["bent"][0] < 0.01 and q["blobs"][0] > 3 * q["bent"][0]
    yield "bridges", q["blobs"][1] > 0.004
    yield "flow close to the energy's distribution", 0 <= ns["F_q"] + lnZ < 0.15 and abs(ns["left_q"] - left) < 0.12
    yield "correction works for both", all(abs(v[2] - left) < 0.07 and abs(v[3] - lnZ) < 0.05 for v in c.values())
    yield "poor flow accepted less", c["poorly trained"][0] < c["well trained"][0] - 0.1
    yield "poor flow alone is off", abs(c["poorly trained"][1] - left) > 0.07
    yield "missing well unnoticed", ns["half_acc"] > 0.6 and lnZ - ns["half_lnZ"] > 0.3
