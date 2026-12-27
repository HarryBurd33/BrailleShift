"""Small, auditable probes. Labels never enter the feature matrix."""

from itertools import combinations, product
from string import ascii_uppercase

import numpy as np

from .data import CUBE

# Iowa Department for the Blind, "How to Read and Write Braille".
DOTS = dict(
    zip(
        ascii_uppercase,
        (
            "1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 "
            "12345 1235 234 2345 136 1236 2456 1346 13456 1356"
        ).split(),
    )
)
PAIRS = tuple(combinations((2, 3, 4, 5), 2))
PRIMARY = (2, 4)
ALPHA = 0.1
SEEDS = (752, 753, 754, 755, 756)
METRICS = ("xor", "and_bal", "joint", "invalid", "dot_a", "dot_b", "logic_joint")


def bits(labels, pair=PRIMARY):
    return np.array(
        [[int(str(d) in DOTS[letter]) for d in pair] for letter in labels], dtype=int
    )


def gates(b):
    return np.column_stack([b[:, 0] ^ b[:, 1], b[:, 0] & b[:, 1]])


def quartets(pair=PRIMARY):
    """Order each group as 00, 10, 01, 11 and enumerate background bits."""
    other = sorted({2, 3, 4, 5} - set(pair))
    background = bits(CUBE, other) @ [1, 2]
    target = bits(CUBE, pair) @ [1, 2]
    return [
        "".join(
            CUBE[i]
            for i in sorted(np.flatnonzero(background == j), key=lambda i: target[i])
        )
        for j in range(4)
    ]


def splits(labels, pair, seed=None):
    """Each row is scored out-of-fold once per run. Seeded splits share letters."""
    fold = np.full(len(labels), -1)
    groups = quartets(pair)
    if seed is None:
        for j, letters in enumerate(groups):
            fold[np.isin(labels, list(letters))] = j
    else:
        rng = np.random.default_rng(seed)
        for letter in CUBE:
            idx = np.flatnonzero(labels == letter)
            fold[idx] = rng.permutation(len(idx)) % 4
    if (
        min(np.count_nonzero(labels == letter) for letter in CUBE) < 4
        or (fold < 0).any()
    ):
        raise ValueError("Expected the complete four-factor cube with repeated samples")
    for j, letters in enumerate(groups):
        yield (letters if seed is None else str(j)), fold != j, fold == j


def fit(x, labels, y, alpha=ALPHA, quadratic=False):
    """Ridge loss averaged equally over letters. Intercept is unpenalized.

    Return a frozen score function. Each target column is fitted independently.
    With quadratic=True add degree-two products after training-only scaling.
    """
    if alpha <= 0:
        raise ValueError("Ridge penalty must be positive")
    _, i, counts = np.unique(labels, return_inverse=True, return_counts=True)
    w = 1.0 / counts[i]
    w /= w.sum()
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2))
    sd[sd < 1e-10] = 1.0
    if quadratic:
        a, b = np.triu_indices(x.shape[1])

    def features(v):
        z = (v - mu) / sd
        return np.column_stack([z, z[:, a] * z[:, b]]) if quadratic else z

    z = features(x)
    center, bias = w @ z, w @ y
    z = z - center
    gram = (z.T * w) @ z
    W = np.linalg.solve(gram + alpha * np.eye(z.shape[1]), (z.T * w) @ (y - bias))

    def predict(v):
        return (features(v) - center) @ W + bias

    return predict


def decisions(scores):
    # Predictions tie at zero class, tolerant of machine roundoff around 1/2.
    return (scores > 0.5 + 1e-12).astype(int)


def summarize(labels, b, scores):
    y = gates(b)
    p = decisions(scores[:, :2])
    q = decisions(scores[:, 2:])
    stats = np.column_stack(
        [
            p == y,
            np.all(p == y, axis=1),
            np.all(p == 1, axis=1),
            q == b,
            np.all(gates(q) == y, axis=1),
        ]
    )
    names = np.unique(labels)
    by_letter = np.array([stats[labels == name].mean(0) for name in names])
    row = by_letter.mean(0)
    carry = np.array([y[labels == name, 1][0] for name in names])
    row[1] = (by_letter[carry == 0, 1].mean() + by_letter[carry == 1, 1].mean()) / 2
    return dict(zip(METRICS, row.tolist()))


def evaluate(labels, x, pair=PRIMARY, seed=None, alpha=ALPHA, quadratic=False):
    b = bits(labels, pair)
    y = np.column_stack([gates(b), b])
    out = np.empty_like(y, dtype=float)
    detail = []
    for name, tr, te in splits(labels, pair, seed):
        model = fit(x[tr], labels[tr], y[tr], alpha, quadratic)
        out[te] = model(x[te])
        if seed is None:
            means = [float(out[labels == letter, 0].mean()) for letter in name]
            contrast = (means[1] + means[2] - means[0] - means[3]) / 2
            detail.append(
                dict(
                    group=name,
                    n=int(te.sum()),
                    contrast=contrast,
                    **summarize(labels[te], b[te], out[te]),
                )
            )
    result = summarize(labels, b, out)
    result["per_letter"] = {
        letter: float(
            (decisions(out[labels == letter, 0]) == y[labels == letter, 0]).mean()
        )
        for letter in CUBE
    }
    return result, detail


def equal_count_check(labels, x, quadratic=False):
    """D,H,L,M versus F,O. One new fit on the other ten cube letters."""
    pos, neg = "DHLM", "FO"
    train = ~np.isin(labels, list(pos + neg))
    y = gates(bits(labels))[:, :1]
    model = fit(x[train], labels[train], y[train], quadratic=quadratic)
    scores = {letter: float(model(x[labels == letter]).mean()) for letter in pos + neg}
    contrast = np.mean([scores[letter] for letter in pos]) - np.mean(
        [scores[letter] for letter in neg]
    )
    return dict(contrast=float(contrast), scores=scores)


def balanced_reference(labels, x, quadratic=False):
    """Compare real XOR with every balanced within-quartet letter assignment.

    The linearity of ridge scores in their target makes all 1,296 refits
    equivalent to a single fit on a basis of *targets* per split. The basis
    never enters x. Centre/scale depend only on training x and letter counts.
    """
    basis = (labels[:, None] == np.array(list(CUBE))).astype(float)
    out = np.empty_like(basis)
    for _, tr, te in splits(labels, PRIMARY):
        model = fit(x[tr], labels[tr], basis[tr], quadratic=quadratic)
        out[te] = model(x[te])
    combinations_per_group = [list(combinations(g, 2)) for g in quartets()]
    assignments = (set().union(*choice) for choice in product(*combinations_per_group))
    tasks = np.array(
        [[letter in positive for letter in CUBE] for positive in assignments],
        dtype=float,
    )
    correct = decisions(out @ tasks.T) == (basis @ tasks.T)
    acc = np.mean([correct[labels == letter].mean(0) for letter in CUBE], axis=0)
    truth = gates(bits(CUBE))[:, 0]
    observed = float(acc[(tasks == truth).all(1)].item())
    return dict(
        total=len(acc),
        at_least=int((acc >= observed - 1e-12).sum()),
        actual=observed,
        median=float(np.median(acc)),
        q05=float(np.quantile(acc, 0.05)),
        q95=float(np.quantile(acc, 0.95)),
    )
