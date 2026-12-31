"""Replay the twelve decoders in docs/holdout-plan.md from the original iCub ZIP.

Only the archive reader and the earlier independent timing replay are reused.
"""

import argparse
import csv
from pathlib import Path
from string import ascii_uppercase
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extensions.icub_check import load_icub
from verification.independent_icub import THRESHOLD, features


FOLDS = ("ABCF", "KLMP", "EHDG", "ORNQ")
HOLDOUT = "IJSTUVWXYZ"
# The low six bits of Unicode Braille patterns are the six dot indicators.
ALPHABET = "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵"


def affine(train, y, test):
    """Solve augmented least squares, leaving the final (bias) column free."""
    n, p = train.shape
    design = np.column_stack((train, np.ones(n)))
    design = np.vstack((design, np.sqrt(0.1 * n) * np.eye(p, p + 1)))
    response = np.vstack((y, np.zeros((p, y.shape[1]))))
    coef = np.linalg.lstsq(design, response, rcond=None)[0]
    return test @ coef[:-1] + coef[-1]


def kernel(left, right):
    # Squaring a dot product counts off-diagonal products twice. Restore
    # one copy of each square before halving to count every monomial once.
    dot = left @ right.T
    squares = (left**2) @ (right**2).T
    return dot + (dot**2 + squares) / 2


def quadratic(train, y, test):
    """Solve the dual with sum(alpha)=0 for an unpenalized intercept."""
    n = len(train)
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = kernel(train, train)
    system[np.diag_indices(n)] += 0.1 * n
    system[n, n] = 0
    response = np.vstack((y, np.zeros(y.shape[1])))
    coef = np.linalg.solve(system, response)
    return kernel(test, train) @ coef[:-1] + coef[-1]


def predict(name, x, y, test):
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    mean = x.mean(axis=0)
    train, test = (x - mean) / scale, (test - mean) / scale
    scores = affine(train, y, test)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite {name} scores")
    d2, d4, xor, both = (scores > THRESHOLD).T
    result = {
        f"{name}_dot2": d2,
        f"{name}_dot4": d4,
        f"{name}_dots_xor": d2 ^ d4,
        f"{name}_dots_and": d2 & d4,
        f"{name}_direct_xor": xor,
        f"{name}_direct_and": both,
    }
    if name in ("AD", "raw"):
        count_score = scores[:, 2] + 2 * scores[:, 3]
        count = np.searchsorted([THRESHOLD, 1.500000000001], count_score, side="left")
        result[f"{name}_count_xor"] = count == 1
        result[f"{name}_count_and"] = count == 2
        scores = quadratic(train, y[:, 2:], test)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {name} quadratic scores")
        result[f"{name}_quadratic_xor"], result[f"{name}_quadratic_and"] = (
            scores > THRESHOLD
        ).T
    return result


def replay(archive):
    raw = load_icub(archive)
    keep = raw["labels"] != "Space"
    labels, reps, scans = (raw[key][keep] for key in ("labels", "repetitions", "X"))
    np.testing.assert_array_equal(labels, np.repeat(list(ascii_uppercase), 200))
    np.testing.assert_array_equal(reps, np.tile(np.arange(200), 26))
    if scans.shape != (5200, 51, 12) or not np.isfinite(scans).all():
        raise ValueError("Expected 5,200 finite 51 × 12 scans")
    patterns = np.repeat([ord(c) for c in ALPHABET], 200)
    d2, d4 = (patterns & 2) != 0, (patterns & 8) != 0
    y = np.column_stack((d2, d4, d2 ^ d4, d2 & d4)).astype(int)
    groups = {c: group for group in (*FOLDS, HOLDOUT) for c in group}
    group = np.array([groups[c] for c in labels])
    cube = group != HOLDOUT
    columns = dict(
        split=np.where(cube, "cube", "holdout"),
        group=group,
        letter=labels,
        repetition=reps,
        dot2=y[:, 0],
        dot4=y[:, 1],
        xor_target=y[:, 2],
        and_target=y[:, 3],
    )
    summary = features(scans)
    inputs = dict(
        A=summary["A"],
        AD=summary["AD"],
        raw=scans.reshape(len(scans), -1),
        sorted=np.sort(scans, axis=1).reshape(len(scans), -1),
    )
    unique, scan_id = np.unique(inputs["raw"], axis=0, return_inverse=True)
    if len(unique) != len(labels):
        raise ValueError("Duplicate 40 Hz scan in the pinned archive.")
    print(
        f"Exact duplicate scans beyond the first occurrence: {len(labels) - len(unique)}"
    )
    for held in (*FOLDS, HOLDOUT):
        test = group == held
        train = cube & ~test
        counts = (3200, 2000) if held == HOLDOUT else (2400, 800)
        if (train.sum(), test.sum()) != counts or set(labels[train]) & set(
            labels[test]
        ):
            raise ValueError(f"Invalid split for {held}")
        overlap = np.intersect1d(scan_id[train], scan_id[test])
        if len(overlap):
            raise ValueError(
                f"{held}: {len(overlap)} identical scan patterns across train and test"
            )
        for name, x in inputs.items():
            for key, values in predict(name, x[train], y[train], x[test]).items():
                if key not in columns:
                    columns[key] = np.full(len(labels), -1)
                columns[key][test] = values
    return columns


def compare(columns, path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        fields = next(reader, [])
        if len(fields) != len(columns) or set(fields) != set(columns):
            raise ValueError(f"{path}: missing, duplicate or unexpected column")
        expected = zip(*(columns[key] for key in fields), strict=True)
        for values in expected:
            row = next(reader, None)
            if row is None:
                raise ValueError(f"{path}: missing rows after line {reader.line_num}")
            if len(row) != len(fields):
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            for field, cell, value in zip(fields, row, values):
                if cell != str(value):
                    raise ValueError(
                        f"{path}:{reader.line_num} {field}: CSV {cell}, replay {value}"
                    )
        if next(reader, None) is not None:
            raise ValueError(f"{path}:{reader.line_num}: extra row")


def report(columns):
    print("split arm xor_tp xor_tn joint_correct invalid")
    positive = columns["xor_target"] == 1
    holdout = {}
    for split in ("cube", "holdout"):
        keep = columns["split"] == split
        for field in sorted(k for k in columns if k.endswith("_xor")):
            arm = field.removesuffix("_xor")
            xor, both = columns[field], columns[f"{arm}_and"]
            right = keep & (xor == positive)
            tp, tn = (right & positive).sum(), (right & ~positive).sum()
            joint = (right & (both == columns["and_target"])).sum()
            invalid = (keep & (xor == 1) & (both == 1)).sum()
            print(split, arm, tp, tn, joint, invalid)
            if split == "holdout":
                holdout[arm] = (7 * tp + 3 * tn, joint)
    candidate, joint = holdout["raw_dots"]
    direct, _ = holdout["raw_direct"]
    gain = candidate - max(direct, 4200)
    verdict = "PASS" if gain >= 420 and joint >= 1000 else "FAIL"
    print(
        f"Holdout {verdict}. Balanced XOR {candidate}/8400 vs direct {direct}/8400. "
        f"Gain {gain:+d} (required +420), joint {joint} (required 1000)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    try:
        columns = replay(args.archive)
        if args.check:
            compare(columns, args.check)
            print(
                f"Matched all {len(columns)} fields on {len(columns['letter'])} scans."
            )
    except (
        AssertionError,
        OSError,
        ValueError,
        csv.Error,
        np.linalg.LinAlgError,
    ) as exc:
        parser.exit(1, f"Independent replay failed: {exc}\n")
    report(columns)


if __name__ == "__main__":
    main()
