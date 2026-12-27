"""Run reproducible analyses on aggregate records. All tasks are retrospective."""

from string import ascii_uppercase

import numpy as np

from .data import CUBE, load
from .edge import replay
from .model import (
    ALPHA,
    PAIRS,
    PRIMARY,
    SEEDS,
    balanced_reference,
    bits,
    decisions,
    equal_count_check,
    evaluate,
    fit,
    gates,
    quartets,
    splits,
)

NAMES = {
    "input": "Encoded input",
    "relative": "Input with centered delays",
    "no_time": "Without timing",
    "delay": "Mean delay alone",
    "response": "Three organoids",
    "block1": "Organoid 1",
    "block2": "Organoid 2",
    "block3": "Organoid 3",
    "single": "Separate recording",
    "power": "Total response alone",
    "normalized": "Block normalization",
    "products": "Centered input + products",
}
ENCODERS = ("input", "relative", "no_time", "delay", "products")
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)


def encode(e, name):
    """No timing estimate uses another sample. e.shape = (rows, 8, 4)."""
    if name == "delay":
        return e[:, :, 3].mean(1, keepdims=True)
    if name == "no_time":
        return e[:, :, :3].reshape(len(e), 24)
    if name in ("relative", "products"):
        e = e.copy()
        e[:, :, 3] -= e[:, :, 3].mean(1, keepdims=True)
    elif name != "input":
        raise ValueError(name)
    return e.reshape(len(e), 32)


def restrict(view):
    labels, x = view
    mask = np.isin(labels, list(CUBE))
    return labels[mask], x[mask]


def features(views, name):
    if name in ENCODERS:
        labels, e = restrict(views["input"])
        return labels, encode(e, name)
    if name == "single":
        return restrict(views["single"])
    labels, x = restrict(views["response"])
    if name == "response":
        return labels, x
    if name == "power":
        return labels, x.sum(1, keepdims=True)
    blocks = x.reshape(-1, 3, 8)
    if name == "normalized":
        # Different denominators by block. A deliberately nonlinear software arm.
        z = blocks / (1.0 + blocks.mean(axis=2, keepdims=True))
        return labels, z.reshape(len(x), 24)
    if name in ("block1", "block2", "block3"):
        return labels, blocks[:, int(name[-1]) - 1, :]
    raise ValueError(name)


def slot_probe(labels, x):
    """Infer alphabet index modulo nine, never feed an index or label to a model."""
    index = np.array([ascii_uppercase.index(letter) for letter in labels])
    result = []
    for band in range(3):
        te = index // 9 == band
        tr = ~te
        mu, sd = x[tr].mean(0), x[tr].std(0)
        z = (x - mu) / np.where(sd > 1e-10, sd, 1.0)
        centers = np.stack([z[tr & (index % 9 == k)].mean(0) for k in range(9)])
        distances = ((z[te, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        correct = distances.argmin(1) == index[te] % 9
        result.append(
            {
                "band": ("A-I", "J-R", "S-Z")[band],
                "correct": int(correct.sum()),
                "n": int(te.sum()),
            }
        )
    return result


def stress(labels, e, name):
    """Change only the shared time offset in the input file, offline.

    Count an example as sensitive if its XOR prediction differs across any of
    the five training-derived mean delays. No new neural data are simulated.
    """
    y = gates(bits(labels))[:, :1]
    flips = np.zeros(len(e), bool)
    for _, tr, te in splits(labels, PRIMARY):
        score = fit(
            encode(e[tr], name), labels[tr], y[tr], quadratic=name == "products"
        )
        anchors = np.quantile(encode(e[tr], "delay"), QUANTILES)
        local = e[te].copy()
        rel = local[:, :, 3] - local[:, :, 3].mean(1, keepdims=True)
        preds = []
        for offset in anchors:
            local[:, :, 3] = rel + offset
            preds.append(decisions(score(encode(local, name)))[:, 0])
        flips[te] = np.ptp(np.stack(preds), axis=0) > 0
    return float(np.mean([flips[labels == k].mean() for k in CUBE]))


def analyze(views, name, assumed):
    labels, x = features(views, name)
    poly = name == "products"
    held, folds = evaluate(labels, x, quadratic=poly)
    seen = [evaluate(labels, x, seed=seed, quadratic=poly)[0]["xor"] for seed in SEEDS]
    ref = balanced_reference(labels, x, quadratic=poly)
    if not np.isclose(ref["actual"], held["xor"]):
        raise RuntimeError("Batched and direct fits disagree")
    pairs = {
        "".join(map(str, p)): evaluate(labels, x, pair=p, quadratic=poly)[0]["xor"]
        for p in PAIRS
    }
    sensitivity = {
        str(a): evaluate(labels, x, alpha=a, quadratic=poly)[0]["xor"]
        for a in (0.01, ALPHA, 1.0)
    }
    count = equal_count_check(labels, x, quadratic=poly)
    check = evaluate(*features(assumed, name), quadratic=poly)[0]
    d = x.shape[1]
    return dict(
        label=NAMES[name],
        d=d + (d * (d + 1) // 2 if poly else 0),
        n=len(labels),
        held=held,
        folds=folds,
        seen=float(np.mean(seen)),
        seed_scores=seen,
        reference=ref,
        pairs=pairs,
        alpha=sensitivity,
        equal_count=count,
        key_check=check["xor"],
        stress=stress(*restrict(views["input"]), name) if name in ENCODERS else None,
    )


def run(folder):
    views, timing, audit, assumed = load(folder)
    labels, x = timing
    ranges = {}
    for letter in ascii_uppercase:
        v = x[labels == letter] / 1000
        ranges[letter] = [float(v.min()), float(v.mean()), float(v.max())]
    all_input_labels, all_complete = views["input"]
    return {
        # Historical Bristol result format, independent of the package version.
        "version": "0.1.0",
        "audit": audit,
        "protocol": {
            "primary": PRIMARY,
            "cube": CUBE,
            "quartets": quartets(),
            "seeds": SEEDS,
            "ridge": ALPHA,
            "offset_quantiles": QUANTILES,
        },
        "timing_ms": ranges,
        "slot": {
            "mean_delay": slot_probe(*timing),
            "responses": slot_probe(*views["response"]),
            "no_time": slot_probe(all_input_labels, encode(all_complete, "no_time")),
            "relative": slot_probe(all_input_labels, encode(all_complete, "relative")),
        },
        "edge": replay(*restrict(views["response"])),
        "models": {name: analyze(views, name, assumed) for name in NAMES},
    }
