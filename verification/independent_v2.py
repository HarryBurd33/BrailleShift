"""Replay docs/replication-plan.md with a dual solver and Unicode Braille."""

import argparse
import csv
from itertools import zip_longest
from pathlib import Path
from string import ascii_uppercase
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extensions.icub_v2 import load_v2  # noqa: E402


TRAIN = "ABCDEFGHKLMNOPQR"
TEST = "IJSTUVWXYZ"
ALPHABET = "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵"


def dual(train, targets, test):
    """Solve in trial space. Equal repetitions give each trial weight 1/n."""
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-10] = 1
    x, t = (train - mean) / scale, (test - mean) / scale
    # Center both sides to leave the intercept unpenalized.
    bias = targets.mean(axis=0)
    center = x.mean(axis=0)
    x -= center
    t -= center
    n = len(x)
    kernel = x @ x.T
    kernel[np.diag_indices(n)] += n * 0.1
    alpha = np.linalg.solve(kernel, targets - bias)
    scores = t @ (x.T @ alpha) + bias
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return scores


def replay(archive):
    data = load_v2(archive)
    labels = np.asarray(data["labels"])
    reps = np.asarray(data["repetitions"])
    scans = np.asarray(data["X"])
    if scans.shape != (2700, 350, 12) or not np.isfinite(scans).all():
        raise ValueError("Expected 2,700 finite 350 × 12 scans")
    if not np.array_equal(labels, np.repeat(["Space", *ascii_uppercase], 100)):
        raise ValueError("Unexpected letters or order")
    if not np.array_equal(reps, np.tile(np.arange(100), 27)):
        raise ValueError("Unexpected repetitions or order")
    labels, reps, scans = labels[100:], reps[100:], scans[100:]
    train = np.isin(labels, list(TRAIN))
    test = np.isin(labels, list(TEST))
    if (train.sum(), test.sum()) != (1600, 1000) or not (train ^ test).all():
        raise ValueError("Invalid letter partition")
    raw = scans.reshape(len(scans), -1)
    unique, ids = np.unique(raw, axis=0, return_inverse=True)
    overlap = np.intersect1d(ids[train], ids[test])
    if len(unique) != len(raw) or len(overlap):
        raise ValueError("Duplicate or shared 100 Hz scan in the pinned archive.")
    print(
        f"Exact duplicates beyond first among 2,600 scans: {len(raw) - len(unique)}. "
        f"Distinct scans in both partitions: {len(overlap)}."
    )
    del unique

    # In Unicode Braille the second and fourth low bits mark dots 2 and 4.
    patterns = np.repeat([ord(c) for c in ALPHABET], 100)
    d2, d4 = (patterns & 2) != 0, (patterns & 8) != 0
    targets = np.column_stack((d2, d4, d2 ^ d4, d2 & d4)).astype(int)
    if targets[test, 2].sum() != 300:
        raise ValueError("Expected 300 positive holdout XOR targets")
    columns = dict(
        split=np.repeat("holdout", 1000),
        group=np.repeat(TEST, 1000),
        letter=labels[test],
        repetition=reps[test],
        dot2=targets[test, 0],
        dot4=targets[test, 1],
        xor_target=targets[test, 2],
        and_target=targets[test, 3],
    )
    amount = np.abs(scans[:, 1:] - scans[:, :-1]).sum(axis=1)
    for name, features in (("A", amount), ("raw", raw)):
        scores = dual(features[train], targets[train], features[test])
        a, b, xor, both = (scores > 0.500000000001).astype(int).T
        columns[f"{name}_dot2"] = a
        columns[f"{name}_dot4"] = b
        columns[f"{name}_direct_xor"] = xor
        columns[f"{name}_direct_and"] = both
        columns[f"{name}_dots_xor"] = a ^ b
        columns[f"{name}_dots_and"] = a & b
    return columns


def compare(columns, path):
    """Compare all fields by name and all rows in the published order."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        fields = next(rows, [])
        if len(fields) != len(columns) or set(fields) != set(columns):
            raise ValueError(f"{path}: missing, duplicate or unexpected column")
        replayed = zip(*(columns[key] for key in fields), strict=True)
        for row, values in zip_longest(rows, replayed):
            if row is None or values is None:
                raise ValueError(
                    f"{path}: missing or extra row near line {rows.line_num}"
                )
            if len(row) != len(fields):
                raise ValueError(f"{path}:{rows.line_num}: malformed row")
            for field, cell, value in zip(fields, row, values):
                if cell != str(value):
                    raise ValueError(
                        f"{path}:{rows.line_num} {field}: CSV {cell}, replay {value}"
                    )


class Metrics(NamedTuple):
    right: np.ndarray
    joint: np.ndarray
    invalid: np.ndarray
    tp: int
    tn: int

    @property
    def balanced(self):
        """Numerator of balanced accuracy in units of 1/4200."""
        return 7 * self.tp + 3 * self.tn


def metrics(columns, arm):
    xor, both = columns[f"{arm}_xor"], columns[f"{arm}_and"]
    positive = columns["xor_target"] == 1
    right = xor == positive
    joint = right & (both == columns["and_target"])
    tp, tn = (right & positive).sum(), (right & ~positive).sum()
    invalid = (xor == 1) & (both == 1)
    return Metrics(right, joint, invalid, int(tp), int(tn))


def report(columns):
    letter = columns["letter"]
    for view in ("A", "raw"):
        direct = metrics(columns, f"{view}_direct")
        dots = metrics(columns, f"{view}_dots")
        for name, result in (("direct", direct), ("dots", dots)):
            print(
                f"{view}_{name} positive recall {result.tp}/300, negative recall {result.tn}/700, "
                f"XOR {result.right.sum()}/1000, balanced {result.balanced}/4200, "
                f"joint {result.joint.sum()}/1000, invalid {result.invalid.sum()}"
            )
        err2 = columns[f"{view}_dot2"] != columns["dot2"]
        err4 = columns[f"{view}_dot4"] != columns["dot4"]
        print(
            "scope direct_xor dots_xor direct_joint dots_joint direct_invalid "
            "dot2_errors dot4_errors xor_fixed xor_lost joint_fixed joint_lost"
        )
        old, new = direct.right, dots.right
        old_joint, new_joint = direct.joint, dots.joint
        counts = np.column_stack(
            (
                old,
                new,
                old_joint,
                new_joint,
                direct.invalid,
                err2,
                err4,
                ~old & new,
                old & ~new,
                ~old_joint & new_joint,
                old_joint & ~new_joint,
            )
        )
        print("all", *counts.sum(axis=0))
        for key in TEST:
            print(key, *counts[letter == key].sum(axis=0))
        if view == "raw":
            gain = dots.balanced - max(direct.balanced, 2100)
            passed = gain >= 210 and new_joint.sum() >= 500
            reversal = new.sum() > old.sum() and dots.balanced < direct.balanced
            print(
                f"Raw {'PASS' if passed else 'FAIL'}. Gain {gain:+d} (required +210), "
                f"joint {new_joint.sum()} (required 500). Reversal: {reversal}."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--check", type=Path, help="Compare every cell of predictions.csv"
    )
    args = parser.parse_args()
    try:
        columns = replay(args.archive)
        if args.check:
            compare(columns, args.check)
            print(
                f"Matched all {len(columns)} fields on {len(columns['letter'])} scans."
            )
    except (OSError, ValueError, csv.Error, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Independent replay failed: {exc}\n")
    report(columns)


if __name__ == "__main__":
    main()
