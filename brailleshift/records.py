"""Validation shared by readers of the frozen iCub prediction table."""

import csv
from math import isclose
from pathlib import Path

LETTERS = "ABCDEFGHKLMNOPQR"
GROUPS = ("ABCF", "KLMP", "EHDG", "ORNQ")
REPETITIONS = 200
ARMS = ("A", "G", "AT", "AD", "AD_perm")
TARGETS = {
    letter: (group, xor, carry)
    for group in GROUPS
    for letter, (xor, carry) in zip(group, ("00", "10", "10", "01"))
}
BITS = tuple(f"{arm}_{gate}" for arm in ARMS for gate in ("xor", "and"))
FIELDS = ("group", "letter", "repetition", "xor_target", "and_target", *BITS)


def read_rows(path: Path, fields: tuple[str, ...]):
    """Reject ambiguous headers and ragged records before interpreting values."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            if next(reader, None) != list(fields):
                raise ValueError(f"{path}: expected header {','.join(fields)}")
            for values in reader:
                if len(values) != len(fields):
                    raise ValueError(
                        f"{path}:{reader.line_num}: expected {len(fields)} columns"
                    )
                yield dict(zip(fields, values))
        except csv.Error as exc:
            raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc


def _check_summary(rows, summary):
    """Recompute the primary metrics before joining predictions to a report."""
    try:
        plan = summary["plan"]
        if (
            plan["letters"],
            plan["groups"],
            plan["per_letter"],
            plan["pair"],
            summary["n"],
        ) != (LETTERS, list(GROUPS), REPETITIONS, [2, 4], len(rows)):
            raise ValueError("Inconsistent primary cohort in results.json")
        for arm in ARMS:
            groups = dict.fromkeys(GROUPS, 0)
            carry_hits = [0, 0]
            invalid = joint = 0
            for row in rows:
                xor, carry = row[arm + "_xor"], row[arm + "_and"]
                hit = xor == row["xor_target"]
                carry_hit = carry == row["and_target"]
                groups[row["group"]] += hit
                carry_hits[int(row["and_target"])] += carry_hit
                joint += hit and carry_hit
                invalid += xor == carry == "1"
            n = len(rows)
            correct = sum(groups.values())
            counts = dict(
                n=n,
                xor_correct=correct,
                joint_correct=joint,
                invalid=invalid,
                groups=list(groups.values()),
            )
            # Each quartet contains three negative AND letters and one positive.
            balanced = (carry_hits[0] / (3 * n // 4) + carry_hits[1] / (n // 4)) / 2
            rates = dict(xor=correct / n, joint=joint / n, and_bal=balanced)
            actual = summary["pairs"]["24"][arm]
            for key, value in counts.items():
                if actual[key] != value:
                    raise ValueError(
                        f"Predictions disagree with results.json for {arm} {key}"
                    )
            for key, value in rates.items():
                if not isclose(actual[key], value, abs_tol=1e-12, rel_tol=0):
                    raise ValueError(
                        f"Predictions disagree with results.json for {arm} {key}"
                    )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed primary summary in results.json: {exc}") from exc


def read_predictions(path: Path, summary=None) -> list[dict[str, str]]:
    """Read one binary prediction for every arm, gate and primary scan."""
    rows, seen = [], set()
    repetitions = {str(i) for i in range(REPETITIONS)}
    for line, row in enumerate(read_rows(path, FIELDS), start=2):
        key = row["letter"], row["repetition"]
        if key[0] not in TARGETS or key[1] not in repetitions:
            raise ValueError(f"{path}:{line}: unexpected scan {key}")
        if key in seen:
            raise ValueError(f"{path}:{line}: duplicate scan {key}")
        seen.add(key)
        if (row["group"], row["xor_target"], row["and_target"]) != TARGETS[key[0]]:
            raise ValueError(f"{path}:{line}: wrong group or targets for {key[0]}")
        if any(row[field] not in ("0", "1") for field in BITS):
            raise ValueError(f"{path}:{line}: expected binary predictions")
        if any(row["AD_" + gate] != row["AD_perm_" + gate] for gate in ("xor", "and")):
            raise ValueError(f"{path}:{line}: AD and AD_perm disagree")
        rows.append(row)
    expected = len(LETTERS) * REPETITIONS
    if len(rows) != expected:
        raise ValueError(f"{path}: expected {expected} unique scans, got {len(rows)}")
    if summary is not None:
        _check_summary(rows, summary)
    return rows
