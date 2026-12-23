MUTANTS = [
    ("best: wrong axis", "table.max(axis=1)", "table.max(axis=0)"),
    ("centre: column means", "table - table.mean(axis=1, keepdims=True)", "table - table.mean(axis=0)"),
    ("centre: silent wrong broadcast", "table - table.mean(axis=1, keepdims=True)", "table - (table.mean(axis=1) if table.shape[0] == table.shape[1] else table.mean(axis=1, keepdims=True))"),
    ("pairs: transposed", "np.abs(a[:, None] - b[None, :])", "np.abs(a[:, None] - b[None, :]).T"),
    ("pairs: no absolute value", "np.abs(a[:, None] - b[None, :])", "(a[:, None] - b[None, :])"),
    ("closest: farthest", "table.argmin(axis=1)", "table.argmax(axis=1)"),
    ("class mean: ignores label", "x[labels == c].mean(axis=0)", "x.mean(axis=0)"),
    ("pick: whole columns", "p[np.arange(len(labels)), labels]", "p[:, labels]"),
]


def claims(ns):
    import numpy as np
    yield "the direct distance matches", np.allclose(ns["table"][3, 6], np.sum((ns["A"][3] - ns["B"][6])**2))
    try:
        ns["marks"] - ns["row_means"]; error = False
    except ValueError:
        error = True
    yield "(3,4) with (3,) is an error, as the table says", error
