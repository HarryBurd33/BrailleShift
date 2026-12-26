"""Verify the one-number timing limit using exact fractions, with optional source audit.

The certificate is transductive. It uses all endpoints, unlike the held-band probe.
No third-party packages or benchmark imports are needed.
"""

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase

KEY = "encoded_tactile_inputs/encoded_tactile_stimulation_parameters.csv"
SHA = "9c6b1013cea3e87ef9c00eca0f55bcbe3864cf84551ffb17e4b71e3eb04dda54"


def certificate(bounds):
    """Find the ordered slot intervals, midpoint cuts, and closest cross-slot pair."""
    if set(bounds) != set(ascii_uppercase):
        raise ValueError("Need all 26 letters.")
    if any(lo > hi for lo, hi in bounds.values()):
        raise ValueError("A range is reversed.")
    intervals = []
    for k in range(9):
        letters = ascii_uppercase[k::9]
        low = min((bounds[ltr][0], ltr) for ltr in letters)
        high = max((bounds[ltr][1], ltr) for ltr in letters)
        intervals.append((low, high))
    pairs = [(one[1], two[0]) for one, two in zip(intervals, intervals[1:])]
    gaps = [hi[0] - lo[0] for lo, hi in pairs]
    if min(gaps) <= 0:
        raise ValueError("Cannot certify strictly ordered, separated slot intervals.")
    cuts = [(lo[0] + hi[0]) / 2 for lo, hi in pairs]
    return min(gaps) / 2, pairs[gaps.index(min(gaps))], cuts, gaps


def source_ranges(folder):
    path = folder / KEY
    if not path.is_file():
        path = folder / path.name
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected source revision.")
    values = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["braille_letter"], int(row["trial_index"])
            region = int(row["stimulation_region_index"])
            if region in values[key]:
                raise ValueError("Repeated region in a single scan.")
            values[key][region] = Fraction(row["trigger_delay_us"])
    if len(values) != 1300 or any(set(v) != set(range(8)) for v in values.values()):
        raise ValueError("Unexpected scan count or region coverage.")
    per_letter = defaultdict(list)
    for (letter, _), v in values.items():
        per_letter[letter].append(sum(v.values()) / 8000)  # 8 regions, 1000 µs per ms
    return {letter: (min(x), max(x)) for letter, x in per_letter.items()}


def read_ranges(result):
    report = json.loads(result.read_text(encoding="utf-8"), parse_float=Fraction)
    return {k: (a, b) for k, (a, _, b) in report["timing_ms"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=Path("example/results.json"))
    parser.add_argument(
        "--data", type=Path, help="Recompute all endpoints from the source CSV."
    )
    args = parser.parse_args()
    bounds = read_ranges(args.result)
    if args.data is not None:
        if source_ranges(args.data) != bounds:
            raise ValueError("Source and report endpoints differ.")
        print("Verified 1,300 eight-region means against the published CSV.")
    radius, (left, right), cuts, gaps = certificate(bounds)
    print("Adjacent gaps in ms", " ".join(f"{float(g):.3f}" for g in gaps))
    print("Midpoint cuts in ms", " ".join(f"{float(c):.4f}" for c in cuts))
    print(f"Every observed slot is recoverable for |error| < {radius} ms.")
    print(
        f"At the boundary {left[1]} and {right[1]} can both give "
        f"{float(left[0] + radius):.3f} ms. Perfect recovery is then impossible."
    )


if __name__ == "__main__":
    main()
