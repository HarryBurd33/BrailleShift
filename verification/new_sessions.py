"""Generate a prospective robot schedule or score its complete prediction CSV."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import random
import sys

SESSIONS = 8
REQUIRED = 7
KEYS = ("session", "slot", "mask")
BITS = (
    "raw_dot2",
    "raw_dot4",
    "raw_direct_xor",
    "raw_direct_and",
    "A_direct_xor",
    "A_direct_and",
)
ALL = frozenset(range(64))
# Unicode Braille encodes dot i in bit i-1. Exclude space and A–Z.
LETTERS = "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵"
NOVEL = ALL - {0} - {ord(c) - 0x2800 for c in LETTERS}
STATES = (0, 8, 32, 40)  # (4,6) = 00, 10, 01, 11
BACKGROUNDS = tuple(m for m in range(64) if not m & 40)


def schedule():
    """Randomized blocks, with each mask twice in each temporal quarter."""
    rng = random.Random(20261231)

    def shuffle(items):
        return sorted(items, key=lambda _: rng.random())

    backgrounds = shuffle(BACKGROUNDS)
    for session, shift in enumerate(shuffle(range(SESSIONS)), 1):
        for quarter in range(4):
            block = [
                base | STATES[(i + quarter + shift) % 4]
                for i, base in enumerate(backgrounds)
            ]
            for slot, mask in enumerate(shuffle(block), quarter * 16 + 1):
                yield session, slot, mask


def read_predictions(source):
    """Validate every key in acquisition order before making any decisions."""
    reader = csv.reader(source, strict=True)
    sessions = {i: {} for i in range(1, SESSIONS + 1)}
    try:
        if next(reader, None) != list(KEYS + BITS):
            raise ValueError(f"Expected header {','.join(KEYS + BITS)}")
        for key in schedule():
            row = next(reader, None)
            if row is None or row[:3] != list(map(str, key)):
                raise ValueError(f"Missing or wrong scheduled row {key}")
            if len(row) != len(KEYS + BITS) or any(
                v not in ("0", "1") for v in row[3:]
            ):
                raise ValueError(f"Expected six binary predictions at {key}")
            session, _, mask = key
            sessions[session][mask] = tuple(map(int, row[3:]))
        if next(reader, None) is not None:
            raise ValueError("Unexpected rows after the last scheduled scan")
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV at line {reader.line_num}") from exc
    return sessions


def gates(a, b):
    return a ^ b, a & b


def metrics(truth, predictions):
    hits = [0, 0]
    joint = invalid = 0
    for target, predicted in zip(truth, predictions, strict=True):
        hits[target[0]] += target[0] == predicted[0]
        joint += target == predicted
        invalid += predicted == (1, 1)
    n = len(truth)
    pos = sum(x for x, _ in truth)
    tn, tp = hits
    return dict(
        n=n,
        positives=pos,
        negatives=n - pos,
        tp=tp,
        tn=tn,
        balanced_xor=(Fraction(tp, pos) + Fraction(tn, n - pos)) / 2,
        joint_correct=joint,
        joint=Fraction(joint, n),
        invalid=invalid,
    )


def dot4(rows, masks):
    """Restrict both denominators to identical, complete 2×2 backgrounds."""
    bases = [b for b in BACKGROUNDS if all((b | state) in masks for state in STATES)]
    fp0, tp0, fp1, tp1 = [
        sum(rows[base | state][1] for base in bases) for state in STATES
    ]
    n = len(bases)
    return dict(
        backgrounds=bases,
        per_cell=n,
        sensitivity_down=Fraction(tp0, n),
        sensitivity_up=Fraction(tp1, n),
        sensitivity_gap=Fraction(tp1 - tp0, n),
        fpr_down=Fraction(fp0, n),
        fpr_up=Fraction(fp1, n),
    )


def evaluate(rows, masks):
    truth, direct, dots, totals, priority = [], [], [], [], []
    for mask in sorted(masks):
        a, b, x, y, u, v = rows[mask]
        truth.append(gates(mask >> 1 & 1, mask >> 3 & 1))
        dots.append(gates(a, b))
        direct.append((x, y))
        totals.append((u, v))
        priority.append((x & (1 - y), y))
    models = {
        "raw_dots": metrics(truth, dots),
        "raw_direct": metrics(truth, direct),
        "A_direct": metrics(truth, totals),
        "and_priority": metrics(truth, priority),
    }
    baseline = max(
        Fraction(1, 2),
        models["raw_direct"]["balanced_xor"],
        models["A_direct"]["balanced_xor"],
    )
    return dict(
        models=models,
        balanced_gain=models["raw_dots"]["balanced_xor"] - baseline,
        matched_dot4=dot4(rows, masks),
    )


def score(source):
    results = []
    for session, rows in read_predictions(source).items():
        novel, full = evaluate(rows, NOVEL), evaluate(rows, ALL)
        results.append(
            dict(
                session=session,
                novel=novel,
                all_masks=full,
                candidate_pass=novel["balanced_gain"] >= Fraction(1, 20)
                and novel["models"]["raw_dots"]["joint"] >= Fraction(1, 2),
                sensitivity_loss=full["matched_dot4"]["sensitivity_gap"]
                <= -Fraction(1, 10),
            )
        )
    decisions = {}
    for key in ("candidate_pass", "sensitivity_loss"):
        count = sum(result[key] for result in results)
        decisions[key] = dict(
            sessions_meeting_rule=count, required=REQUIRED, met=count >= REQUIRED
        )
    return dict(
        scope="Submitted bits only. Acquisition, independence and model freeze unverified.",
        decisions=decisions,
        sessions=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schedule", help="Write the fixed acquisition CSV to stdout")
    commands.add_parser(
        "score", help="Write the session report to stdout"
    ).add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "schedule":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(KEYS)
        writer.writerows(schedule())
        return
    try:
        with args.predictions.open(encoding="utf-8", newline="") as source:
            report = score(source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, default=float, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
