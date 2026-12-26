"""Describe paired XOR and joint correctness in saved iCub predictions."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def correctness(row, arm):
    xor = row[f"{arm}_xor"] == row["xor_target"]
    joint = xor and row[f"{arm}_and"] == row["and_target"]
    return xor, joint


def xor_net(counts):
    return counts["corrections"] - counts["regressions"]


def xor_changes(counts):
    return counts["corrections"] + counts["regressions"]


def print_counts(label, counts):
    unchanged = counts["both_correct"] + counts["both_wrong"]
    joint_net = counts["joint_corrections"] - counts["joint_regressions"]
    print(
        f"{label:<7} {counts['n']:>4} {counts['corrections']:>11}"
        f" {counts['regressions']:>11} {unchanged:>9}"
        f" {counts['both_correct']:>12} {counts['both_wrong']:>10}"
        f" {xor_net(counts):>+7} {joint_net:>+9}"
    )


def report(rows, baseline):
    overall = Counter()
    groups = defaultdict(Counter)
    letters = defaultdict(Counter)
    for row in rows:
        old_xor, old_joint = correctness(row, baseline)
        new_xor, new_joint = correctness(row, "AD")
        if old_xor == new_xor:
            outcome = "both_correct" if new_xor else "both_wrong"
        else:
            outcome = "corrections" if new_xor else "regressions"
        for counts in (overall, groups[row["group"]], letters[row["letter"]]):
            counts["n"] += 1
            counts[outcome] += 1
            counts["joint_corrections"] += new_joint and not old_joint
            counts["joint_regressions"] += old_joint and not new_joint

    print(f"\nAD vs {baseline}")
    print(
        "Scope      N Corrections Regressions Unchanged Both_correct Both_wrong XOR_net Joint_net"
    )
    print_counts("Overall", overall)
    for group, counts in sorted(groups.items()):
        print_counts(group, counts)
    print("\nBy letter")
    for letter, counts in sorted(letters.items()):
        print_counts(letter, counts)

    largest = max(abs(xor_net(counts)) for counts in letters.values())
    leaders = [
        f"{letter} ({xor_net(counts):+d})"
        for letter, counts in sorted(letters.items())
        if abs(xor_net(counts)) == largest
    ]
    print("Largest absolute letter contributions to XOR net: " + ", ".join(leaders))
    most_changes = max(xor_changes(counts) for counts in letters.values())
    most_changed_letters = [
        letter
        for letter, counts in sorted(letters.items())
        if xor_changes(counts) == most_changes
    ]
    print(
        f"Most XOR changes by letter ({most_changes}): "
        + ", ".join(most_changed_letters)
    )
    if baseline == "G":
        print("Leave-one-letter-out XOR net (remaining rows):")
        for letter, counts in sorted(letters.items()):
            remaining = overall["n"] - counts["n"]
            print(
                f"  omit {letter}: {xor_net(overall) - xor_net(counts):+d} ({remaining})"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to predictions.csv")
    args = parser.parse_args()
    binary_columns = {
        f"{arm}_{task}" for arm in ("AD", "G", "AT") for task in ("xor", "and")
    }
    binary_columns.update({"xor_target", "and_target"})
    with args.path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        missing = (binary_columns | {"group", "letter"}) - set(reader.fieldnames or [])
        if missing:
            parser.error(f"missing columns: {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if any(row[column] not in {"0", "1"} for column in binary_columns):
                parser.error(
                    f"line {reader.line_num}: expected binary predictions and targets"
                )
            if not row["group"] or not row["letter"]:
                parser.error(f"line {reader.line_num}: expected a group and letter")
            rows.append(row)
    if not rows:
        parser.error("no prediction rows")
    print(
        "Descriptive paired counts. Joint correctness requires correct XOR and AND on the same row."
    )
    for baseline in ("G", "AT"):
        report(rows, baseline)


if __name__ == "__main__":
    main()
