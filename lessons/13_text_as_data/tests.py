SEEDS = range(2)
MUTANTS = [
    ("count: repeated pairs lost", "np.add.at(C, (ids[:-1], ids[1:]), 1)", "C[ids[:-1], ids[1:]] += 1"),
    ("count: transposed", "(ids[:-1], ids[1:])", "(ids[1:], ids[:-1])"),
    ("probabilities: columns", "(C + alpha).sum(axis=1, keepdims=True)", "(C + alpha).sum(axis=0, keepdims=True)"),
    ("model: averages the vectors", "self.table(x).flatten(1)", "self.table(x).mean(1, keepdim=True).expand(-1, x.shape[1], -1).flatten(1)"),
    ("merge: overlapping", "out.append(new); i += 2", "out.append(new); i += 1"),
]


def claims(ns):
    import numpy as np
    b, n = ns["ng"], ns["neural"]
    yield "training falls, held-out stops improving", np.all(np.diff(b[:, 0]) < 0) and 2 <= b[:, 1].argmin() <= 7 and b[-1, 1] > b[:, 1].min()
    yield "long contexts mostly unseen", 0.25 < b[-1, 2] < 0.42
    yield "n-gram with 1 character agrees with the bigram table", abs(b[1, 1] - ns["bigram_bits"]) < 0.02
    yield "network with context 1 matches the bigram", abs(n[1] - ns["bigram_bits"]) < 0.06
    yield "network beats the best n-gram", n[8] < ns["best_ngram"] - 0.02
    yield "16 is worse than 8", n[16] > n[8] + 0.02
    yield "same letter similar, vowels only weakly", ns["same_letter"] > ns["other_letter"] + 0.25 and 0.03 < ns["within"] - ns["between"] < 0.25
    yield "bpe shortens the text", len(ns["tokens"]) < 0.65 * ns["start_len"]
