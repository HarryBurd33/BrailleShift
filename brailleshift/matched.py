"""Exploratory 22-letter refits on the two recording sets in docs/matched-plan.md."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory

import numpy as np

from extensions import icub_check, icub_v2
from .decoding import compare_release, predict_fold, publish
from .icub import ROOT
from .model import ALPHA, DOTS
from .records import read_rows
from .scorecard import metrics, pair

PLAN_HASH = "0956cf81c71e863ee7b67cb2d81d836b7cd84ce6470442e80d1efc080d888590"
BLOCKS = {"matched": ("KMUX", "ONZY"), "balanced": ("ABCF", "EHDG")}
ARCHIVES = {40: icub_check, 100: icub_v2}
ARMS = ("raw_direct", "and_priority", "xor_priority", "raw_dots", "A_direct")
KEYS = ("hz", "block", "family", "letter", "repetition")
TARGETS = ("dot2", "dot4", "dot6", "xor_target", "and_target")
PREDICTIONS = (
    "raw_dot2",
    "raw_dot4",
    *(f"{a}_{g}" for a in ARMS for g in ("xor", "and")),
)
NOTICE = (
    f"{icub_check.NOTICE}\n{icub_v2.NOTICE}\n"
    "License https://creativecommons.org/licenses/by/4.0/\n"
    "Exploratory refits on different training letters. No original recordings included."
)


def check_plan():
    plan = (ROOT / "docs/matched-plan.md").read_bytes().replace(b"\r\n", b"\n")
    if sha256(plan).hexdigest() != PLAN_HASH or ALPHA != 0.1:
        raise ValueError("Matched analysis differs from the recorded protocol.")


def partitions(labels, reps, repetitions):
    """Every test family is excluded in full from its own 22-letter fit."""
    if not (
        np.array_equal(labels, np.repeat(list(ascii_uppercase), repetitions))
        and np.array_equal(reps, np.tile(np.arange(repetitions), 26))
    ):
        raise ValueError("Expected the complete A-Z repetition sequence.")
    seen = set()
    for block, families in BLOCKS.items():
        for family in families:
            test = np.isin(labels, list(family))
            if seen.intersection(family) or test.sum() != 4 * repetitions:
                raise ValueError(f"Overlapping or incomplete family {family}.")
            seen.update(family)
            yield block, family, ~test, test


def resolve(xor, both):
    """Return the two fixed conflict policies in (XOR, AND) order."""
    return dict(
        and_priority_xor=xor & (1 - both),
        and_priority_and=both,
        xor_priority_xor=xor,
        xor_priority_and=both & (1 - xor),
    )


def _cross_check(scans, labels, train, test, rows):
    """Recompute fitted bits with an alternate solver, label key and change transform."""
    from verification.independent_decoding import ALPHABET, affine
    from verification.independent_v2 import dual

    symbols = dict(zip(ascii_uppercase, map(ord, ALPHABET), strict=True))
    codes = np.array([symbols[letter] for letter in labels])
    a, b, six = ((codes >> i) & 1 for i in (1, 3, 5))
    targets = np.column_stack((a ^ b, a & b, a, b))
    expected = dict(
        dot2=a[test],
        dot4=b[test],
        dot6=six[test],
        xor_target=(a ^ b)[test],
        and_target=(a & b)[test],
    )
    raw = scans.reshape(len(scans), -1)
    change = np.abs(scans[:, 1:] - scans[:, :-1]).sum(axis=1)
    for view, matrix, width in (("raw", raw, 4), ("A", change, 2)):
        x, y, z = matrix[train], targets[train, :width], matrix[test]
        if x.shape[1] > len(x):
            scores = dual(x, y, z)
        else:
            mu, sd = x.mean(0), x.std(0)
            sd[sd < 1e-10] = 1
            scores = affine((x - mu) / sd, y, (z - mu) / sd)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite replay scores.")
        xor, both, *dots = (scores > 0.500000000001).T
        expected[f"{view}_direct_xor"] = xor
        expected[f"{view}_direct_and"] = both
        if view == "raw":
            d2, d4 = dots
            conflict = xor & both
            expected.update(
                raw_dot2=d2,
                raw_dot4=d4,
                raw_dots_xor=d2 != d4,
                raw_dots_and=d2 & d4,
                and_priority_xor=np.where(conflict, 0, xor),
                and_priority_and=both,
                xor_priority_xor=xor,
                xor_priority_and=np.where(conflict, 0, both),
            )
    for key in (*TARGETS, *PREDICTIONS):
        if not np.array_equal(expected[key], [r[key] for r in rows]):
            raise ValueError(f"Alternate solver disagrees on {key}.")


def refit(source, hz, *, check=False):
    spec = ARCHIVES[hz]
    keep = source["labels"] != "Space"
    scans, labels, reps = (source[k][keep] for k in ("X", "labels", "repetitions"))
    count = spec.REPETITIONS_PER_LABEL
    if scans.shape != (26 * count, *spec.TRIAL_SHAPE) or not np.isfinite(scans).all():
        raise ValueError(f"Unexpected {hz} Hz recordings.")
    scans[scans == 0] = 0.0  # Equal signed zeros must have the same trace digest.
    matrices = {
        "raw": scans.reshape(len(scans), -1),
        "A": np.abs(np.diff(scans, axis=1)).sum(axis=1),
    }
    hashes = np.array([sha256(scan).digest() for scan in scans], dtype=object)
    audit = dict(duplicate_rows=len(scans) - len(set(hashes)), shared_traces={})
    rows = []
    for block, family, train, test in partitions(labels, reps, count):
        audit["shared_traces"][family] = len(set(hashes[train]) & set(hashes[test]))
        fold = []
        for _, item in predict_fold(
            matrices, labels, reps, family, train, test, controls=False
        ):
            item.update(resolve(*pair(item, "raw_direct")))
            item["dot6"] = int("6" in DOTS[item["letter"]])
            fold.append(
                dict(
                    hz=hz,
                    block=block,
                    family=family,
                    **{
                        k: item[k]
                        for k in ("letter", "repetition", *TARGETS, *PREDICTIONS)
                    },
                )
            )
        if check:
            _cross_check(scans, labels, train, test, fold)
        rows.extend(fold)
    return rows, audit


def load_rows(path):
    rows = []
    for row in read_rows(path, (*KEYS, *TARGETS, *PREDICTIONS)):
        for key in ("hz", "repetition", *TARGETS, *PREDICTIONS):
            if (
                not row[key].isascii()
                or not row[key].isdecimal()
                or str(int(row[key])) != row[key]
            ):
                raise ValueError(f"Invalid integer in {key}.")
            row[key] = int(row[key])
        rows.append(row)
    validate(rows)
    return rows


def validate(rows):
    expected = [
        (hz, block, family, c, rep)
        for hz, spec in ARCHIVES.items()
        for block, families in BLOCKS.items()
        for family in families
        for c in sorted(family)
        for rep in range(spec.REPETITIONS_PER_LABEL)
    ]
    if len(rows) != len(expected):
        raise ValueError("Incomplete matched predictions.")
    for i, (row, key) in enumerate(zip(rows, expected, strict=True)):
        if tuple(row[k] for k in KEYS) != key:
            raise ValueError(f"Unexpected prediction key at row {i}.")
        a, b, six = (int(d in DOTS[row["letter"]]) for d in "246")
        if tuple(row[k] for k in TARGETS) != (a, b, six, a ^ b, a & b):
            raise ValueError(f"Wrong targets at row {i}.")
        if any(row[k] not in (0, 1) for k in PREDICTIONS):
            raise ValueError(f"Nonbinary prediction at row {i}.")
        a, b = row["raw_dot2"], row["raw_dot4"]
        if pair(row, "raw_dots") != (a ^ b, a & b):
            raise ValueError(f"Bad dot composition at row {i}.")
        policy = resolve(*pair(row, "raw_direct"))
        if any(row[k] != v for k, v in policy.items()):
            raise ValueError(f"Bad priority decision at row {i}.")


def dot4(rows):
    """Condition on *true* dot 6. Only defined for the two matched families."""
    result = {}
    for state, key in enumerate(("down", "up")):
        cells = Counter((r["dot4"], r["raw_dot4"]) for r in rows if r["dot6"] == state)
        tp, fp = cells[1, 1], cells[0, 1]
        pos, neg = tp + cells[1, 0], fp + cells[0, 0]
        if not pos or not neg:
            raise ValueError("Missing matched dot-4 cell.")
        result[key] = dict(
            positives=pos,
            negatives=neg,
            tp=tp,
            fp=fp,
            sensitivity=tp / pos,
            fpr=fp / neg,
        )
    result["sensitivity_gap"] = (
        result["up"]["sensitivity"] - result["down"]["sensitivity"]
    )
    return result


def pooled(rows):
    truth = Counter(
        (r["xor_target"], r["and_target"])
        for r in rows
        if pair(r, "raw_direct") == (1, 1)
    )
    return dict(
        n=len(rows),
        conflicts_by_truth={
            f"{a}{b}": truth[a, b] for a, b in ((0, 0), (1, 0), (0, 1))
        },
        models={name: metrics(rows, name) for name in ARMS},
    )


def scorecard(rows, audits):
    validate(rows)
    report = dict(plan_sha256=PLAN_HASH, n=len(rows), archives={})
    for hz, spec in ARCHIVES.items():
        # Neither pinned A-Z cohort contains any duplicate traces. Verify the
        # invariant here, never infer it from the table of binary decisions.
        audit = audits[hz]
        families = {f for group in BLOCKS.values() for f in group}
        if not (
            isinstance(audit, dict)
            and audit.keys() == {"duplicate_rows", "shared_traces"}
            and isinstance(audit["shared_traces"], dict)
            and audit["shared_traces"].keys() == families
            and all(
                type(v) is int and v == 0
                for v in (audit["duplicate_rows"], *audit["shared_traces"].values())
            )
        ):
            raise ValueError(f"Unexpected audit for pinned {hz} Hz archive.")
        study = dict(
            source=spec.NOTICE, archive_sha256=spec.ARCHIVE_SHA256, audit=audit
        )
        sample = [r for r in rows if r["hz"] == hz]
        for block in BLOCKS:
            subset = [r for r in sample if r["block"] == block]
            study[block] = pooled(subset)
            if block == "matched":
                groups = {
                    f: dot4([r for r in subset if r["family"] == f])
                    for f in BLOCKS[block]
                }
                study[block].update(
                    dot4_by_family=groups,
                    dot4_pooled=dot4(subset),
                    lower_in_both=all(
                        t["sensitivity_gap"] < 0 for t in groups.values()
                    ),
                )
        report["archives"][str(hz)] = study
    return report


def run(archive, v2, folder, *, check=False):
    check_plan()
    rows, audit40 = refit(icub_check.load_icub(archive), 40, check=check)
    more, audit100 = refit(icub_v2.load_v2(v2), 100, check=check)
    rows.extend(more)
    report = scorecard(rows, {40: audit40, 100: audit100})
    if check:
        with TemporaryDirectory() as tmp:
            publish(Path(tmp), rows, report, NOTICE)
            compare_release(folder, Path(tmp))
    else:
        publish(folder, rows, report, NOTICE)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="40 Hz ZIP")
    parser.add_argument("v2", type=Path, help="100 Hz sample file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, default=Path("results/matched"))
    mode.add_argument(
        "--check", type=Path, help="Refit with both solvers and verify this directory"
    )
    args = parser.parse_args()
    try:
        result = run(
            args.archive, args.v2, args.check or args.out, check=args.check is not None
        )
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Matched analysis failed: {exc}\n")
    verb = "Checked" if args.check else "Wrote"
    print(
        f"{verb} {result['n']:,} exploratory rows and {result['n'] * len(PREDICTIONS):,} output bits."
    )


if __name__ == "__main__":
    main()
