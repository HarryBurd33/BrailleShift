"""Independently audit each prediction and both exploratory clock shifts."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

from independent_icub import CODES, LETTERS, THRESHOLD, features, fit_predict, load_icub

if not __debug__:
    raise RuntimeError("Run without -O to enable verification.")

release = Path(__file__).resolve().parents[1]
raw = load_icub(Path(sys.argv[1]))
keep = np.isin(raw["labels"], list(LETTERS))
labels, repetitions = raw["labels"][keep], raw["repetitions"][keep]
inputs = features(raw["X"][keep])
assert (inputs["A"].sum(axis=1) > 0).all()
assert len(labels) == 3200 and all((labels == c).sum() == 200 for c in LETTERS)
mask_2, mask_4 = 1 << 1, 1 << 3
groups = [
    "".join(CODES[base | mask] for mask in (0, mask_2, mask_4, mask_2 | mask_4))
    for base in sorted(CODES)
    if base & (mask_2 | mask_4) == 0
]
truth = {
    letter: targets
    for group in groups
    for letter, targets in zip(group, ((0, 0), (1, 0), (1, 0), (0, 1)))
}
y = np.array([truth[letter] for letter in labels], dtype=bool)
with (release / "icub/predictions.csv").open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
expected_rows = {(row["letter"], int(row["repetition"])): row for row in rows}
assert len(rows) == len(expected_rows) == len(labels)
with (release / "icub/results.json").open(encoding="utf-8") as file:
    summary = json.load(file)
assert groups == summary["plan"]["groups"]
predictions = {
    shift: {arm: np.empty_like(y) for arm in inputs} for shift in (0, -100, 100)
}
for group in groups:
    test = np.isin(labels, list(group))
    for arm, inputs_for_arm in inputs.items():
        for shift in predictions:
            shifted_inputs = inputs_for_arm.copy()
            if arm == "G":
                shifted_inputs[test] += shift
            elif arm == "AT":
                shifted_inputs[test, 12:] += shift
            predictions[shift][arm][test] = (
                fit_predict(shifted_inputs, y, test) > THRESHOLD
            )
    for index in np.flatnonzero(test):
        row = expected_rows.pop((labels[index], repetitions[index]))
        assert row["group"] == group
        for output, suffix in enumerate(("xor", "and")):
            assert int(row[f"{suffix}_target"]) == y[index, output]
            for arm, prediction in predictions[0].items():
                assert int(row[f"{arm}_{suffix}"]) == prediction[index, output], (
                    labels[index],
                    repetitions[index],
                    arm,
                    suffix,
                )
assert not expected_rows
print(
    "Matched 16,000 primary prediction pairs (32,000 bits) and all target/group metadata."
)
for shift in (-100, 100):
    for arm, predicted in predictions[shift].items():
        changed = predicted != predictions[0][arm]
        metrics = {
            "xor_changes": int(changed[:, 0].sum()),
            "any_changes": int(changed.any(axis=1).sum()),
            "xor_correct": int((predicted[:, 0] == y[:, 0]).sum()),
        }
        assert metrics == summary["exploratory_shift"][str(shift)][arm], (
            shift,
            arm,
            metrics,
        )
        print(f"{shift:+4d} {arm:7} {metrics}")
