"""Refit the specified tactile decoders at 100 Hz on a separate recording set."""

import argparse
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from extensions.icub_v2 import ARCHIVE_SHA256, NOTICE, load_v2
from .data import CUBE
from .decoding import predict_fold, publish
from .icub import ROOT
from .model import ALPHA
from .scorecard import (
    HOLDOUT,
    REPLICATION_ARMS,
    REPLICATION_VIEWS,
    check_scan_audit,
    sensitivity,
    summarize,
    validate,
    verdict,
)

PLAN_HASH = "78497676c293575b10340d247a5676eb2b8c64a4bd8560a64318da55565f8a01"


def check_plan():
    plan = (ROOT / "docs/replication-plan.md").read_bytes().replace(b"\r\n", b"\n")
    if sha256(plan).hexdigest() != PLAN_HASH or ALPHA != 0.1:
        raise ValueError("Replication settings differ from the published plan.")


def split(labels, reps):
    if not (
        np.array_equal(labels, np.repeat(list(ascii_uppercase), 100))
        and np.array_equal(reps, np.tile(np.arange(100), 26))
    ):
        raise ValueError("Expected all 100 repetitions of A-Z.")
    train = np.isin(labels, list(CUBE))
    test = np.isin(labels, list(HOLDOUT))
    if (train.sum(), test.sum()) != (1600, 1000) or np.any(train == test):
        raise ValueError("Invalid replication partition.")
    return train, test


def scorecard(rows, audit):
    check_scan_audit(audit, repetitions=100)
    validate(rows, replication=True)
    held = summarize(rows, REPLICATION_ARMS, REPLICATION_VIEWS)
    models = held["models"]
    result = verdict(models, repetitions=100)
    gain = models["raw_dots"]["xor_correct"] - models["raw_direct"]["xor_correct"]
    result.update(
        ordinary_gain=gain, reversal=gain > 0 and result["candidate"] < result["direct"]
    )
    return dict(
        source=NOTICE,
        archive_sha256=ARCHIVE_SHA256,
        plan_sha256=PLAN_HASH,
        n=len(rows),
        audit=audit,
        holdout=held,
        exploratory=sensitivity(models, held["letters"]),
        verdict=result,
    )


def run(path, folder):
    check_plan()
    source = load_v2(path)
    keep = source["labels"] != "Space"
    x, labels, reps = (source[k][keep] for k in ("X", "labels", "repetitions"))
    del source
    train, test = split(labels, reps)
    if x.shape != (2600, 350, 12) or not np.isfinite(x).all():
        raise ValueError("Expected 2,600 finite 350 by 12 recordings.")
    # Compare complete scans, treating +0.0 and -0.0 identically.
    x[x == 0] = 0.0
    raw = x.reshape(len(x), -1)
    keys = [sha256(row).digest() for row in raw]
    train_traces = {keys[i] for i in np.flatnonzero(train)}
    test_traces = {keys[i] for i in np.flatnonzero(test)}
    audit = dict(
        duplicate_rows=len(x) - len(set(keys)),
        shared_traces=len(train_traces & test_traces),
    )
    matrices = {"A": np.abs(np.diff(x, axis=1)).sum(axis=1), "raw": raw}
    rows = [
        row
        for _, row in predict_fold(
            matrices, labels, reps, HOLDOUT, train, test, controls=False
        )
    ]
    report = scorecard(rows, audit)
    publish(folder, rows, report, NOTICE)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/replication"))
    args = p.parse_args()
    try:
        result = run(args.archive, args.out)
    except (OSError, ValueError, ArithmeticError) as exc:
        p.exit(1, f"Replication failed: {exc}\n")
    for name, row in result["holdout"]["models"].items():
        print(
            f"{name:14} XOR {row['xor']:.2%}   balanced {row['balanced_xor']:.2%}   "
            f"joint {row['joint']:.2%}"
        )
    print(result["verdict"])


if __name__ == "__main__":
    main()
