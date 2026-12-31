"""Recount saved decisions offline. Try docs/decision-lab.md before revealing scores."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from brailleshift import matched, scorecard  # noqa: E402

FIELDS = ("tp", "tn", "fn", "fp", "joint_correct")


def recount(rows, miss_cost):
    """Keep original decisions intact and score both hypothetical priority rules."""
    result = matched.pooled(
        [row | matched.resolve(*scorecard.pair(row, "raw_direct")) for row in rows]
    )
    for m in result["models"].values():
        m["fn"] = m["positives"] - m["tp"]
        m["fp"] = m["negatives"] - m["tn"]
        m["cost"] = miss_cost * m["fn"] + m["fp"]
    v = [row for row in rows if row["letter"] == "V"]
    if v:
        result["v_swaps"] = scorecard.dot_errors(v, "raw")["both"]
        result["v_joint"] = scorecard.metrics(v, "raw_dots")["joint_correct"]
    return result


def show(label, result):
    print(f"\n{label} ({result['n']} scans)")
    print("method          TP   TN   FN   FP  cost      XOR balanced    joint  (1,1)")
    for arm in ("raw_direct", "raw_dots", "A_direct", "and_priority", "xor_priority"):
        m = result["models"][arm]
        print(
            f"{arm:13} {m['tp']:4} {m['tn']:4} {m['fn']:4} {m['fp']:4} {m['cost']:5}"
            f" {m['xor']:8.2%} {m['balanced_xor']:8.2%} {m['joint']:8.2%} {m['invalid']:6}"
        )
    truth = result["conflicts_by_truth"]
    print(
        "Truth at raw_direct conflicts (XOR, AND)  ",
        *[f"{k}={v}" for k, v in truth.items()],
    )
    if "v_swaps" in result:
        print(
            f"On V the dot model swapped both dots on {result['v_swaps']} of {result['v_joint']} joint hits."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        nargs=5,
        type=int,
        metavar=("TP", "TN", "FN", "FP", "JOINT"),
        help="Check 40 Hz holdout raw_direct counts without showing answers.",
    )
    parser.add_argument(
        "--miss-cost", type=int, default=3, help="Cost per XOR miss (default 3)."
    )
    args = parser.parse_args(argv)
    if args.miss_cost < 1:
        parser.error("--miss-cost must be a positive integer")

    first = scorecard.load_rows(ROOT / "decoding/predictions.csv")
    held = recount([r for r in first if r["split"] == "holdout"], args.miss_cost)
    if args.check is not None:
        direct = held["models"]["raw_direct"]
        wrong = [k for k, value in zip(FIELDS, args.check) if direct[k] != value]
        if wrong:
            print("Recheck", *wrong)
            return 1
        print("All five 40 Hz holdout counts match.")
        return 0

    second = scorecard.load_rows(ROOT / "replication/predictions.csv", replication=True)
    print(
        f"XOR cost = {args.miss_cost} x FN + FP. Priorities are exploratory changes to raw_direct."
    )
    show("40 Hz holdout", held)
    show("100 Hz holdout", recount(second, args.miss_cost))
    show(
        "40 Hz exploratory",
        recount([r for r in first if r["split"] == "cube"], args.miss_cost),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
