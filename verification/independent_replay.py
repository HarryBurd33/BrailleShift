"""Standalone audit of replay cost. Only CSV + json + numpy, no package imports."""

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O to enable all verification checks.")
SCALE = 1 << 16
BYTE_POLICIES = {"adaptive", "trained", "fixed", "hindsight", "full"}
REPLAY_COUNTS = (
    "wrong_labels",
    "quantization_changes",
    "fallback_unknown_width",
    "early",
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--result", type=Path, default=Path("example/results.json"))
args = parser.parse_args()
try:
    truth = json.loads(args.result.read_text(encoding="utf-8"))["edge"]
except (OSError, ValueError, KeyError, TypeError) as exc:
    parser.error(f"could not read replay result {args.result}: {exc}")
if not isinstance(truth, dict):
    parser.error("edge must be an object")
for key in ("n", "scale", "disagreement", *REPLAY_COUNTS):
    if type(truth.get(key)) is not int:
        parser.error(f"edge.{key} must be an integer")
if truth["scale"] != SCALE:
    parser.error(f"edge.scale must equal {SCALE}")
if truth["disagreement"] != 0:
    parser.error("edge.disagreement must equal 0")
published_totals = truth.get("totals")
if (
    not isinstance(published_totals, dict)
    or published_totals.keys() != BYTE_POLICIES
    or any(type(value) is not int for value in published_totals.values())
):
    parser.error("edge.totals must contain exactly the five integer byte totals")
base = args.data
file = base / "derived" / "three_organoid_24_channel_spike_counts.csv"
if not file.is_file():
    file = base / file.name
try:
    payload = file.read_bytes()
except OSError as exc:
    parser.error(f"could not read merged counts: {exc}")
if (
    sha256(payload).hexdigest()
    != "4f8360a98d9fa58b588ca4e777ed7fc77b93e49d42a0c5afcf9bd49f56cef7c2"
):
    parser.error(f"SHA-256 mismatch for {file}")
groups = ("ABCF", "KLMP", "EHDG", "ORNQ")
target = {
    c: ((0, 0), (1, 0), (1, 0), (0, 1))[i]
    for group in groups
    for i, c in enumerate(group)
}
with StringIO(payload.decode("utf-8-sig"), newline="") as stream:
    rows = [
        (r[1], tuple(map(int, r[4:])))
        for r in list(csv.reader(stream))[1:]
        if r[1] in target and (r[1], r[3]) != ("R", "51")
    ]
assert len(rows) == truth["n"] == 791
labels = np.array([r[0] for r in rows])
x = np.array([r[1] for r in rows], np.int64)
y = np.array([target[letter] for letter in labels])
ks = np.array([int(max(v)).bit_length() for v in x])
assert np.all((x >= 0) & (x <= 65535))
totals = Counter()
extras = Counter()
disagreements = 0
regret = Counter()
cmp_trained = Counter()
for group in groups:
    test = np.isin(labels, list(group))
    tr = ~test
    # Ridge via least squares on row-scaled training examples and 24 extra regularization rows.
    count = Counter(labels[tr])
    p = np.array([1 / (12 * count[letter]) for letter in labels[tr]])
    mean = np.average(x[tr], axis=0, weights=p)
    sd = np.sqrt(np.average((x[tr] - mean) ** 2, axis=0, weights=p))
    design = np.column_stack((np.ones(len(x)), (x - mean) / sd))
    reg = np.column_stack((np.zeros(24), np.eye(24) * np.sqrt(0.1)))
    m = np.linalg.lstsq(
        np.vstack((design[tr] * np.sqrt(p[:, None]), reg)),
        np.vstack((y[tr] * np.sqrt(p[:, None]), np.zeros((24, 2)))),
        rcond=None,
    )[0]
    raw = m[1:] / sd[:, None]
    coef = np.rint(raw * SCALE).astype(np.int64)
    b = np.rint((m[0] - mean @ raw - 0.5) * SCALE).astype(np.int64)
    assert np.all((np.abs(coef).sum(axis=0) * 65535 + abs(b)) < 2**62)
    dense = x @ coef + b > 0
    extras["wrong_labels"] += int(np.sum(np.any(dense[test] != y[test], axis=1)))
    extras["quantization_changes"] += int(
        np.sum(np.any(dense[test] != (design[test] @ m > 0.5 + 1e-12), axis=1))
    )
    norms = abs(coef).reshape(3, 8, 2).sum(axis=1)
    gain = [
        [Fraction(int(s), int(t)) for s, t in zip(block, norms.sum(axis=0))]
        for block in norms
    ]
    for k in sorted(set(ks.tolist())):
        # States here are COUNT OF EXPOSED PLANES, not remaining lengths.
        idx = np.flatnonzero(ks == k)
        V = x[idx]
        train, held = tr[idx], test[idx]
        states = sorted(product(range(k + 1), repeat=3), key=sum)
        unsettled = {}
        dp = {(0, 0, 0): (0, "")}
        oracle = np.full(len(idx), 999)
        for state in states:
            # Round each coordinate down and up to the extremal integer
            # values consistent with observed MSBs. Test vertex dot products.
            step = 2 ** (k - np.repeat(state, 8))
            lo = V - (V % step)
            hi = lo + (step - 1)
            uncertain = []
            for j in range(2):
                w = coef[:, j]
                z1 = np.where(w > 0, lo, hi) @ w + b[j]
                z2 = np.where(w > 0, hi, lo) @ w + b[j]
                assert np.all((z1 <= V @ w + b[j]) & (z2 >= V @ w + b[j]))
                uncertain.append((z1 <= 0) & (z2 > 0))
            active = np.column_stack(uncertain)
            unsettled[state] = active
            resolved = ~active.any(axis=1)
            oracle[resolved] = np.minimum(oracle[resolved], 1 + sum(state))
            if sum(state):
                ways = []
                for i, d in enumerate(state):
                    if d:
                        prev = list(state)
                        prev[i] -= 1
                        prev = tuple(prev)
                        assert (unsettled[prev] | ~active).all()
                        cost, seq = dp[prev]
                        ways.append(
                            (
                                cost + int(unsettled[prev][train].any(axis=1).sum()),
                                seq + str(i + 1),
                            )
                        )
                dp[state] = min(ways)
        assert not unsettled[(k,) * 3].any()
        if train.any():
            data = truth["plans"][group][str(k)]
            assert data["n"] == train.sum()
            assert dp[(k,) * 3] == (data["minimum_plane_bytes"], data["order"])
            plan = dp[(k,) * 3][1]
        else:
            extras["fallback_unknown_width"] += int(held.sum())
            plan = "123" * k

        def charge(i, plan=None):
            state = [0, 0, 0]
            while True:
                a = unsettled[tuple(state)][i]
                if not a.any():
                    step = 2 ** (k - np.repeat(state, 8))
                    lo = V[i] - V[i] % step
                    return 1 + sum(state), lo @ coef + b > 0
                if plan:
                    nxt = int(plan[sum(state)]) - 1
                else:
                    nxt = max(
                        (d for d in range(3) if state[d] < k),
                        key=lambda d: 2 ** (k - 1 - state[d])
                        * sum(gain[d][j] for j in (0, 1) if a[j]),
                    )
                state[nxt] += 1

        for i in np.flatnonzero(held):
            opt = int(oracle[i])
            ad, adaptive_pred = charge(i)
            tx, trained_pred = charge(i, plan)
            fx, fixed_pred = charge(i, "123" * k)
            expected = dense[idx[i]]
            disagreements += int(
                any(
                    np.any(pred != expected)
                    for pred in (adaptive_pred, trained_pred, fixed_pred)
                )
            )
            assert opt <= min(ad, tx, fx)
            regret[ad - opt] += 1
            cmp_trained[int(np.sign(ad - tx))] += 1
            totals.update(
                dict(adaptive=ad, trained=tx, fixed=fx, hindsight=opt, full=1 + 3 * k)
            )
            extras["early"] += int(ad < 1 + 3 * k)
            extras["tested_prefix_states"] += len(states)
        print(group, k, held.sum(), int(oracle[held].sum()), dp[(k,) * 3], flush=True)
print(totals, extras, regret, cmp_trained)
assert dict(totals) == published_totals, "edge.totals disagree with independent replay"
assert disagreements == truth["disagreement"], (
    "edge.disagreement disagrees with independent replay"
)
for key in REPLAY_COUNTS:
    assert extras[key] == truth[key], f"edge.{key} disagrees with independent replay"

assert extras["tested_prefix_states"] == 170983
assert regret == {0: 620, 1: 160, 2: 11}
assert cmp_trained == {-1: 40, 0: 730, 1: 21}
print(
    "Verified all 170,983 prefix states, seven training schedules and all five byte totals."
)
