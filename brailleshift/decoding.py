"""Run the dot-decoding experiment specified in docs/holdout-plan.md."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from extensions.icub_check import NOTICE, load_icub
from .data import CUBE
from .icub import ROOT, features, write_csv
from .model import ALPHA, bits, decisions, fit, gates, quartets
from .scorecard import HOLDOUT, PLAN_HASH, scorecard


def check_plan():
    raw = (ROOT / "docs/holdout-plan.md").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != PLAN_HASH or ALPHA != 0.1:
        raise ValueError("Ten-letter study settings differ from the published plan.")


def cohort(source):
    """Keep A-Z in archive order, validate keys and audit duplicate traces."""
    mask = source["labels"] != "Space"
    x, labels, reps = (source[k][mask] for k in ("X", "labels", "repetitions"))
    if not (
        x.shape == (5200, 51, 12)
        and np.isfinite(x).all()
        and np.array_equal(labels, np.repeat(list(ascii_uppercase), 200))
        and np.array_equal(reps, np.tile(np.arange(200), 26))
    ):
        raise ValueError("Expected one finite scan for each A-Z repetition 0-199.")
    # Array equality also counts +0.0 and -0.0 as identical.
    _, ids = np.unique(x.reshape(len(x), -1), axis=0, return_inverse=True)
    train = np.isin(labels, list(CUBE))
    audit = {
        "duplicate_rows": len(x) - len(np.unique(ids)),
        "shared_traces": len(np.intersect1d(ids[train], ids[~train])),
    }
    return x, labels, reps, audit


def partitions(labels):
    """The ten test letters never enter a training fold, including scaling."""
    cube = np.isin(labels, list(CUBE))
    for name in [*quartets(), HOLDOUT]:
        test = np.isin(labels, list(name))
        train = cube & ~test
        expected = (3200, 2000) if name == HOLDOUT else (2400, 800)
        if (train.sum(), test.sum()) != expected or set(labels[train]) & set(
            labels[test]
        ):
            raise ValueError(f"Invalid training or test set for {name}")
        yield name, train, test


def representations(x):
    a, _, _, d = features(x)
    return {
        "A": a,
        "AD": np.column_stack((a, d)),
        "sorted": np.sort(x, axis=1).reshape(len(x), -1),
        "raw": x.reshape(len(x), -1),
    }


def product_kernel(x, z):
    """Inner product for [x, x_i x_j for i <= j], with each cross term once."""
    g = x @ z.T
    squares = (x * x) @ (z * z).T
    # The square of the dot product includes each off-diagonal term twice.
    squares += g * g
    g += 0.5 * squares
    return g


def quadratic_scores(train, target, test):
    """Dual ridge with an unpenalized intercept for equal-sized letter groups.

    Avoid materializing the 188,190 columns of the expanded raw design.
    The centered kernel must use the training mean for new examples too.
    """
    n = len(train)
    mean, scale = train.mean(0), train.std(0)
    scale[scale < 1e-10] = 1
    z = (train - mean) / scale
    kernel = product_kernel(z, z)
    column_mean = kernel.mean(0)
    kernel -= column_mean
    kernel -= kernel.mean(1, keepdims=True)
    kernel.flat[:: n + 1] += ALPHA * n
    bias = target.mean(0)
    dual = np.linalg.solve(kernel, target - bias)
    # Predict in batches so peak memory depends mainly on the training set.
    scores = []
    for start in range(0, len(test), 256):
        cross = product_kernel((test[start : start + 256] - mean) / scale, z)
        cross -= column_mean
        cross -= cross.mean(1, keepdims=True)
        scores.append(cross @ dual + bias)
    return np.vstack(scores)


def count_gates(scores):
    """Decode a count using only the direct XOR and AND regression scores."""
    count = scores[:, 0] + 2 * scores[:, 1]
    # Compare to the published cutoffs directly. Subtracting 1 first can
    # round a tie just above the smaller threshold.
    estimate = (count > 0.500000000001).astype(int) + (count > 1.500000000001)
    return np.column_stack((estimate == 1, estimate == 2)).astype(int)


def decode(name, train, train_labels, test, *, controls=True):
    """Fit on one training fold. Test labels are deliberately absent."""
    dots = bits(train_labels)
    target = gates(dots)
    y = np.column_stack((target, dots))
    # Independent columns share only the design matrix and factorization.
    scores = fit(train, train_labels, y)(test)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite affine predictions.")
    direct, dot_predictions = np.hsplit(decisions(scores), 2)
    models = {"direct": direct, "dots": gates(dot_predictions)}
    if controls and name in ("AD", "raw"):
        models["count"] = count_gates(scores[:, :2])
        if name == "AD":
            quad = fit(train, train_labels, target, quadratic=True)(test)
        else:
            quad = quadratic_scores(train, target, test)
        if not np.isfinite(quad).all():
            raise ArithmeticError("Nonfinite quadratic predictions.")
        models["quadratic"] = decisions(quad)
    columns = {f"{name}_dot{i}": v for i, v in zip((2, 4), dot_predictions.T)}
    for method, pred in models.items():
        for gate, v in zip(("xor", "and"), pred.T):
            columns[f"{name}_{method}_{gate}"] = v
    return columns


def predict_fold(matrices, labels, reps, group, train, test, *, controls=True):
    """Attach test metadata only after generating every model decision."""
    columns = {}
    for name, values in matrices.items():
        columns.update(
            decode(name, values[train], labels[train], values[test], controls=controls)
        )
    targets = bits(labels[test])
    for j, i in enumerate(np.flatnonzero(test)):
        a, b = map(int, targets[j])
        yield (
            i,
            dict(
                split="holdout" if group == HOLDOUT else "cube",
                group=group,
                letter=str(labels[i]),
                repetition=int(reps[i]),
                dot2=a,
                dot4=b,
                xor_target=a ^ b,
                and_target=a & b,
                **{k: int(v[j]) for k, v in columns.items()},
            ),
        )


def predict(x, labels, reps):
    matrices = representations(x)
    rows = [None] * len(x)
    for group, train, test in partitions(labels):
        for i, row in predict_fold(matrices, labels, reps, group, train, test):
            if rows[i] is not None:
                raise ValueError("Duplicate test assignment.")
            rows[i] = row
    if None in rows:
        raise ValueError("Incomplete prediction coverage.")
    return rows


def run(archive, folder):
    check_plan()
    x, labels, reps, audit = cohort(load_icub(archive))
    rows = predict(x, labels, reps)
    report = scorecard(rows, audit)
    publish(folder, rows, report, NOTICE)
    return report


def publish(folder, rows, report, notice):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "predictions.csv", rows)
    (folder / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (folder / "NOTICE.txt").write_text(
        notice + "\nDerived dot and gate predictions and summaries by BrailleShift.\n",
        encoding="utf-8",
    )


def compare_release(expected, generated):
    for file in ("predictions.csv", "results.json", "NOTICE.txt"):
        if (expected / file).read_text(encoding="utf-8") != (
            generated / file
        ).read_text(encoding="utf-8"):
            raise ValueError(f"Replay differs in {expected / file}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/decoding"))
    args = parser.parse_args()
    try:
        result = run(args.archive, args.out)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"Decoding failed: {exc}\n")
    for name in ("cube", "holdout"):
        print(name, "  XOR     balanced XOR   joint")
        for arm, row in result[name]["models"].items():
            print(
                f"{arm:18} {row['xor']:7.2%} {row['balanced_xor']:7.2%} {row['joint']:7.2%}"
            )
    print(result["verdict"])


if __name__ == "__main__":
    main()
