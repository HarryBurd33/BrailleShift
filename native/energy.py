"""Integrate a synchronized voltage, current and GPIO capture of bs_replay."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

POLICIES = ("full", "trained", "adaptive")
FIELDS = ["time_s", "voltage_v", "current_a", "marker"]


def windows(stream, max_gap_s):
    """Yield duration, joules and sample count for each complete high pulse."""
    if not math.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Supply a positive, finite maximum sample gap in seconds")
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != FIELDS:
        raise ValueError(f"Expected CSV header {','.join(FIELDS)}")
    previous = None
    for row in rows:
        if len(row) != 4 or row[3] not in ("0", "1"):
            raise ValueError(f"Invalid sample or marker at line {rows.line_num}")
        time, voltage, current = map(float, row[:3])
        power = voltage * current
        high = row[3] == "1"
        if not (
            math.isfinite(time)
            and math.isfinite(power)
            and voltage > 0
            and current >= 0
        ):
            raise ValueError(
                f"Invalid time, voltage or current at line {rows.line_num}"
            )
        if previous is None:
            if high:
                raise ValueError("Capture must start with marker low")
        else:
            last_time, last_power, was_high = previous
            dt = time - last_time
            if not 0 < dt <= max_gap_s:
                raise ValueError(
                    f"Non-increasing time or sample gap at line {rows.line_num}"
                )
            # Place each edge halfway between samples. Integrate linearly
            # interpolated power only on the high part of the interval.
            if high != was_high:
                midpoint = last_time + dt / 2
                edge_power = (last_power + power) / 2
                if high:
                    start = midpoint
                    joules = dt * (edge_power + power) / 4
                    samples = 1
                else:
                    joules += dt * (last_power + edge_power) / 4
                    if samples < 2 or not (0 < joules < math.inf and midpoint > start):
                        raise ValueError("Undersampled or invalid energy window")
                    yield midpoint - start, joules, samples
            elif high:
                samples += 1
                joules += dt * (last_power + power) / 2
        previous = time, power, high
    if previous is None or previous[2]:
        raise ValueError("Capture must end with marker low")


def analyze(stream, *, rounds, passes, max_gap_s):
    if not (1 <= rounds <= 65535 and 1 <= passes <= 65535):
        raise ValueError("Choose 1 to 65535 rounds and passes")
    pulses = iter(windows(stream, max_gap_s))
    count = 791 * passes
    results = []
    minimum_samples = math.inf
    for turn in range(rounds):
        seconds = dict.fromkeys(POLICIES, 0.0)
        joules = dict.fromkeys(POLICIES, 0.0)
        for _ in range(4):  # one window per policy per fold
            for k in range(3):
                policy = POLICIES[(turn + k) % 3]
                pulse = next(pulses, None)
                if pulse is None:
                    raise ValueError(f"Missing marker window in round {turn + 1}")
                duration, energy, samples = pulse
                minimum_samples = min(minimum_samples, samples)
                seconds[policy] += duration
                joules[policy] += energy
        ratio = joules["adaptive"] / joules["trained"]
        if not all(
            math.isfinite(x) for x in (*seconds.values(), *joules.values(), ratio)
        ):
            raise ValueError("Numeric overflow in round totals")
        results.append(
            {"seconds": seconds, "joules": joules, "adaptive_over_trained": ratio}
        )
    if next(pulses, None) is not None:
        raise ValueError("Extra marker window")
    return {
        "passes": passes,
        "records_per_policy_per_round": count,
        "max_allowed_gap_s": max_gap_s,
        "min_high_samples": minimum_samples,
        "rounds": results,
        "median_seconds_per_record": {
            p: median(row["seconds"][p] for row in results) / count for p in POLICIES
        },
        "median_joules_per_record": {
            p: median(row["joules"][p] for row in results) / count for p in POLICIES
        },
        "median_adaptive_over_trained_energy": median(
            row["adaptive_over_trained"] for row in results
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--max-gap-s", type=float, required=True)
    args = parser.parse_args()
    try:
        with args.capture.open(encoding="utf-8-sig", newline="") as stream:
            result = analyze(
                stream, rounds=args.rounds, passes=args.passes, max_gap_s=args.max_gap_s
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
