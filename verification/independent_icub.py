"""Replay the locked iCub experiment with a separate feature and ridge implementation.

Only the verified archive reader is shared with the experiment. Example:
python verification/independent_icub.py data/reading_braille_data.zip --check scores.csv
"""

import argparse
import csv
from itertools import combinations
from math import isclose
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extensions.icub_check import load_icub


# Unicode Braille encodes dot i in bit i-1 of the pattern number.
LETTERS = "ABCDEFGHKLMNOPQR"
PATTERNS = dict(zip(LETTERS, "⠁⠃⠉⠙⠑⠋⠛⠓⠅⠇⠍⠝⠕⠏⠟⠗"))
CODES = {ord(pattern) - 0x2800: letter for letter, pattern in PATTERNS.items()}
THRESHOLD = 0.500000000001


def features(scans):
    """Accumulate the first moment one 25 ms interval at a time."""
    amount = np.zeros((len(scans), 12))
    moment = np.zeros_like(amount)
    for t in range(1, 51):
        change = np.abs(scans[:, t] - scans[:, t - 1])
        amount += change
        moment += change * (25 * t)

    total = amount.sum(axis=1, keepdims=True)
    global_time = moment.sum(axis=1, keepdims=True) / np.where(total > 0, total, 1)
    local_time = np.broadcast_to(global_time, amount.shape).copy()
    np.divide(moment, amount, out=local_time, where=amount > 0)
    relative = local_time - global_time
    order = np.random.default_rng(752).permutation(12)
    return {
        "A": amount,
        "G": global_time,
        "AT": np.hstack((amount, local_time)),
        "AD": np.hstack((amount, relative)),
        "AD_perm": np.hstack((amount, relative[:, order])),
    }


def fit_predict(x, y, test):
    # Every retained letter has exactly 200 scans, so equal sample weights
    # give equal letter weights. Centering eliminates the free intercept.
    train = x[~test]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-10] = 1
    targets = y[~test].astype(float)
    intercept = targets.mean(axis=0)
    p = x.shape[1]
    # Multiply the mean-loss objective by n before augmenting the design.
    penalty = np.sqrt(0.1 * len(train)) * np.eye(p)
    design = np.vstack(((train - mean) / scale, penalty))
    response = np.vstack((targets - intercept, np.zeros((p, 2))))
    weights = np.linalg.lstsq(design, response, rcond=None)[0]
    return ((x[test] - mean) / scale) @ weights + intercept


def replay(archive):
    raw = load_icub(archive)
    keep = np.isin(raw["labels"], list(LETTERS))
    labels = raw["labels"][keep]
    if any(np.count_nonzero(labels == letter) != 200 for letter in LETTERS):
        raise ValueError("Expected 200 scans per letter")
    inputs = features(raw["X"][keep])
    rows = {}
    for i, j in combinations(range(2, 6), 2):
        pair = f"{i}{j}"
        left, right = 1 << (i - 1), 1 << (j - 1)
        groups = [
            "".join(CODES[base | mask] for mask in (0, left, right, left | right))
            for base in sorted(CODES)
            if (base & (left | right)) == 0
        ]
        if pair == "24" and groups != ["ABCF", "KLMP", "EHDG", "ORNQ"]:
            raise ValueError(f"Unexpected primary groups {groups}")
        # Each quartet is ordered 00, 10, 01, 11. Use a truth table.
        truth = {}
        for group in groups:
            truth.update(zip(group, [(0, 0), (1, 0), (1, 0), (0, 1)]))
        y = np.array([truth[letter] for letter in labels], dtype=bool)
        for group in groups:
            test = np.isin(labels, list(group))
            expected = y[test]
            scores = {arm: fit_predict(x, y, test) for arm, x in inputs.items()}
            np.testing.assert_allclose(
                scores["AD"], scores["AD_perm"], rtol=0, atol=1e-10
            )
            np.testing.assert_array_equal(
                scores["AD"] > THRESHOLD, scores["AD_perm"] > THRESHOLD
            )
            for arm, score in scores.items():
                predicted = score > THRESHOLD
                correct = predicted == expected
                joint = correct.all(axis=1)
                recalls = [correct[expected[:, 1] == bit, 1].mean() for bit in (0, 1)]
                rows[pair, arm, group] = {
                    "n": len(expected),
                    "xor_correct": int(correct[:, 0].sum()),
                    "joint_correct": int(joint.sum()),
                    "xor": float(correct[:, 0].mean()),
                    "joint": float(joint.mean()),
                    "and_bal": float(np.mean(recalls)),
                    "invalid": int(predicted.all(axis=1).sum()),
                }
    if len(rows) != 120:
        raise ValueError(f"Expected 120 independent rows, got {len(rows)}")
    return rows


def compare(rows, path):
    pending = rows.copy()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        fields = [
            "pair",
            "arm",
            "group",
            "n",
            "xor_correct",
            "joint_correct",
            "xor",
            "joint",
            "and_bal",
            "invalid",
        ]
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected fold header in {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed fold")
            key = row["pair"], row["arm"], row["group"]
            if key not in pending:
                raise ValueError(f"Unexpected or duplicate row {key}")
            for field, value in pending.pop(key).items():
                if isinstance(value, float):
                    same = isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-12)
                else:
                    same = row[field] == str(value)
                if not same:
                    raise ValueError(f"{key} {field}: CSV {row[field]}, replay {value}")
    if pending:
        raise ValueError(
            f"Missing {len(pending)} rows, including {next(iter(pending))}"
        )
    print(f"Matched all {len(rows)} groups across pairs and arms in {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    try:
        rows = replay(args.archive)
        if args.check:
            compare(rows, args.check)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Independent replay failed: {exc}\n")
    print("pair arm n xor_correct joint_correct and_bal")
    for pair, arm in dict.fromkeys((p, a) for p, a, _ in rows):
        subset = [v for (p, a, _), v in rows.items() if (p, a) == (pair, arm)]
        counts = [
            sum(r[k] for r in subset) for k in ("n", "xor_correct", "joint_correct")
        ]
        print(pair, arm, *counts, f"{np.mean([r['and_bal'] for r in subset]):.9f}")


if __name__ == "__main__":
    main()
