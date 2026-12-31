"""Freeze two change-total decoders and test each on both recording sets."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from extensions import icub_check, icub_v2
from .data import CUBE
from .decoding import compare_release, publish
from .icub import ROOT
from .model import ALPHA, bits, decisions, fit, gates
from .records import read_rows
from .scorecard import HOLDOUT, load_rows, metrics

NOTICE = (
    f"{icub_check.NOTICE}\n{icub_v2.NOTICE}\n"
    "License https://creativecommons.org/licenses/by/4.0/\n"
    "Frozen change-total decoders across both archives. No recordings included."
)
PLAN = "b1f462085c16dfbf2444d6380b0b2da06ccf44dce40a07497b24a5cd68d4a78c"
SETS = {40: ("decoding", 200), 100: ("replication", 100)}
OUTPUTS = (
    "A_direct_xor",
    "A_direct_and",
    "A_dot2",
    "A_dot4",
    "A_dots_xor",
    "A_dots_and",
)
COLUMNS = (
    "train_hz",
    "test_hz",
    "letter",
    "repetition",
    "xor_target",
    "and_target",
    *OUTPUTS,
)


def amount(data, hz):
    """Extract one 12-channel vector per scan without using cohort statistics."""
    keep = data["labels"] != "Space"
    x, labels, reps = (data[k][keep] for k in ("X", "labels", "repetitions"))
    repeats = SETS[hz][1]
    if (
        x.shape != (26 * repeats, 51 if hz == 40 else 350, 12)
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Unexpected {hz} Hz scans.")
    if not (
        np.array_equal(labels, np.repeat(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), repeats))
        and np.array_equal(reps, np.tile(np.arange(repeats), 26))
    ):
        raise ValueError(f"Wrong {hz} Hz keys.")
    return np.abs(np.diff(x, axis=1)).sum(axis=1), labels, reps


def freeze(x, labels):
    """No target-set argument. Equal repetitions give each letter equal weight."""
    train = np.isin(labels, list(CUBE))
    a, letters = x[train], labels[train]
    dots = bits(letters)
    targets = np.column_stack((gates(dots), dots))
    return fit(a, letters, targets)


def cross_check(x, labels, test, predictions):
    """Alternate augmented least squares and independently coded dot labels."""
    from verification.independent_decoding import affine, ALPHABET, FOLDS

    idx = np.isin(labels, list("".join(FOLDS)))
    train = x[idx]
    codes = np.array([ord(ALPHABET[ord(c) - 65]) for c in labels[idx]])
    a, b = (codes >> 1) & 1, (codes >> 3) & 1
    mu, sd = train.mean(0), train.std(0)
    sd[sd < 1e-10] = 1
    values = affine(
        (train - mu) / sd, np.column_stack((a ^ b, a & b, a, b)), (test - mu) / sd
    )
    if not np.isfinite(values).all() or not np.array_equal(
        values > 0.500000000001, predictions
    ):
        raise ValueError("Independent transfer decisions disagree.")


def predict(sets):
    rows = []
    for src, (x, labels, _) in sets.items():
        model = freeze(x, labels)
        for dst, (values, names, reps) in sets.items():
            test = np.isin(names, list(HOLDOUT))
            scores = model(values[test])
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite transfer scores.")
            print(
                f"{src} to {dst} Hz: {np.count_nonzero(scores == 0.500000000001)} "
                f"threshold ties among {scores.size:,} fitted scores."
            )
            pred = decisions(scores)
            cross_check(x, labels, values[test], pred)
            targets = gates(bits(names[test]))
            output = np.column_stack((pred, gates(pred[:, 2:])))
            for letter, rep, truth, results in zip(
                names[test], reps[test], targets, output, strict=True
            ):
                rows.append(
                    dict(
                        zip(
                            COLUMNS,
                            [
                                src,
                                dst,
                                str(letter),
                                int(rep),
                                *map(int, truth),
                                *map(int, results),
                            ],
                            strict=True,
                        )
                    )
                )
    return rows


def summarize(rows):
    plan = (ROOT / "docs/transfer-check-plan.md").read_bytes().replace(b"\r\n", b"\n")
    if sha256(plan).hexdigest() != PLAN or ALPHA != 0.1:
        raise ValueError("Transfer protocol changed.")
    reports = {}
    positive_calls = {}
    for dst, (folder, _) in SETS.items():
        reference = [
            r
            for r in load_rows(
                ROOT / folder / "predictions.csv", replication=dst == 100
            )
            if r["split"] == "holdout"
        ]
        for src in SETS:
            subset = [r for r in rows if r["train_hz"] == src and r["test_hz"] == dst]
            if len(subset) != len(reference):
                raise ValueError("Incomplete transfer cohort.")
            for r, expected in zip(subset, reference, strict=True):
                if any(r[k] != expected[k] for k in COLUMNS[2:6]):
                    raise ValueError("Wrong transfer identity or label.")
                if any(r[k] not in (0, 1) for k in OUTPUTS):
                    raise ValueError("Non-binary transfer decision.")
                if src == dst and any(r[k] != expected[k] for k in OUTPUTS):
                    raise ValueError(
                        "Within-set control disagrees with the original release."
                    )
                a, b = r["A_dot2"], r["A_dot4"]
                if (a ^ b, a & b) != (r["A_dots_xor"], r["A_dots_and"]):
                    raise ValueError("Inconsistent transfer logic.")
            positive_calls[f"{src}_to_{dst}"] = {
                key: sum(r[key] for r in subset) for key in OUTPUTS
            }
            for arm in ("A_direct", "A_dots"):
                model = metrics(subset, arm)
                ref = metrics(reference, arm)
                model["predicted_positive"] = (
                    model["tp"] + model["negatives"] - model["tn"]
                )
                model["balanced_gap"] = model["balanced_xor"] - ref["balanced_xor"]
                # Use exact class counts to avoid floating roundoff at -5 points.
                pos, neg = model["positives"], model["negatives"]
                model["shortfall"] = (
                    10
                    * (
                        (model["tp"] - ref["tp"]) * neg
                        + (model["tn"] - ref["tn"]) * pos
                    )
                    < -pos * neg
                )
                reports[f"{src}_to_{dst}_{arm}"] = model
    if len(rows) != 6000:
        raise ValueError("Unexpected transfer row count.")
    return {
        "plan_sha256": PLAN,
        "archive_sha256": {
            "40": icub_check.ARCHIVE_SHA256,
            "100": icub_v2.ARCHIVE_SHA256,
        },
        "positive_calls": positive_calls,
        "comparisons": reports,
    }


def read_transfer(path):
    rows = []
    for row in read_rows(path, COLUMNS):
        for key in COLUMNS:
            if key != "letter":
                if (
                    not row[key].isascii()
                    or not row[key].isdecimal()
                    or str(int(row[key])) != row[key]
                ):
                    raise ValueError(f"Invalid transfer {key}.")
                row[key] = int(row[key])
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("v2", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path)
    mode.add_argument("--out", type=Path, default=Path("results/transfer"))
    args = p.parse_args()
    try:
        sets = {
            40: amount(icub_check.load_icub(args.archive), 40),
            100: amount(icub_v2.load_v2(args.v2), 100),
        }
        rows = predict(sets)
        report = summarize(rows)
        if args.check:
            with TemporaryDirectory() as folder:
                publish(Path(folder), rows, report, NOTICE)
                compare_release(args.check, Path(folder))
        else:
            publish(args.out, rows, report, NOTICE)
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        p.exit(1, f"Transfer failed: {exc}\n")
    for key, m in report["comparisons"].items():
        print(
            f"{key:22} balanced XOR {m['balanced_xor']:.2%}  joint {m['joint']:.2%}  predicted positives {m['predicted_positive']}/{m['n']}"
        )


if __name__ == "__main__":
    main()
