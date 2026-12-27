"""Bit-plane replay on stored records, with no simulated tissue or network.

A packet is one width byte followed by three contiguous streams. Stream b has
one byte per bit plane of its eight channels, most significant plane first.
The decoder's only interface to a record is get_byte(offset). Each call is a
logical random-access read. Neither wire traffic nor energy is measured.
"""

import operator
from itertools import product

import numpy as np

from .model import bits, decisions, fit, gates, splits
from .schedule import schedules

SCALE = 1 << 16
LIMIT = (1 << 63) - 1


def pack(row):
    """Store 24 nonnegative uint16 counts, with one width for this record."""
    xs = [operator.index(i) for i in row]
    if len(xs) != 24 or any(i < 0 or i > 65535 for i in xs):
        raise ValueError("Expected 24 unsigned 16-bit counts")
    k = max(xs).bit_length()
    out = bytearray([k])
    for b in range(3):
        for shift in reversed(range(k)):
            out.append(sum(((xs[8 * b + i] >> shift) & 1) << i for i in range(8)))
    return bytes(out)


def reader(packet):
    """Local source checks framing. Integrity checks sit outside the byte model."""
    if not packet or packet[0] > 16 or len(packet) != 1 + 3 * packet[0]:
        raise ValueError("Malformed packet")
    return packet.__getitem__


def quantize(model):
    """Fold centering, scaling and the threshold into two integer score functions."""
    c = model(np.zeros((1, 24)))[0]
    w = model(np.eye(24)) - c
    a = np.column_stack((c - 0.5, w.T))
    rows = tuple(tuple(round(float(t) * SCALE) for t in row) for row in a)
    for bias, *coeff in rows:
        if abs(bias) + 65535 * sum(abs(v) for v in coeff) > LIMIT:
            raise OverflowError("Need wider accumulators")
    return rows


def dense(heads, values):
    """Exact integer reference. Zero is class 0."""
    return tuple(
        int(h[0] + sum(w * int(v) for w, v in zip(h[1:], values)) > 0) for h in heads
    )


def bounds(heads):
    """Per head, cache the negative and positive coefficient sums of each block."""
    return tuple(
        tuple(
            (
                sum(min(0, w) for w in h[1 + b * 8 : 9 + b * 8]),
                sum(max(0, w) for w in h[1 + b * 8 : 9 + b * 8]),
            )
            for b in range(3)
        )
        for h in heads
    )


def intervals(prefix_scores, remain, sums):
    return tuple(
        (
            p + sum(((1 << r) - 1) * neg for r, (neg, _) in zip(remain, head)),
            p + sum(((1 << r) - 1) * pos for r, (_, pos) in zip(remain, head)),
        )
        for p, head in zip(prefix_scores, sums)
    )


def infer(get_byte, heads, policy="adaptive", trace=False, schedule=None):
    """Exact integer decisions by querying one 8-channel plane at a time.

    Steer by guaranteed interval-width reduction, independent of the next byte.
    A fixed order queries blocks 1, 2, 3 at each bit position.
    """
    if policy not in ("adaptive", "fixed"):
        raise ValueError("Unknown policy")
    k = get_byte(0)
    if not 0 <= k <= 16:
        raise ValueError("Invalid width")
    remain = [k] * 3
    scores = [h[0] for h in heads]
    sums = bounds(heads)
    mass = [max(1, sum(hi - lo for lo, hi in t)) for t in sums]
    steps = []
    size, last = 1, None
    while True:
        ranges = intervals(scores, remain, sums)
        uncertain = [i for i, (lo, hi) in enumerate(ranges) if lo <= 0 < hi]
        if trace:
            steps.append({"block": last, "bytes": size, "ranges": ranges})
        if not uncertain:
            return tuple(int(lo > 0) for lo, _ in ranges), size, steps

        def gain(b):
            if policy == "fixed":
                return remain[b]
            # Integer equivalent of reduction / total magnitude for two heads.
            return (1 << (remain[b] - 1)) * sum(
                (sums[i][b][1] - sums[i][b][0]) * mass[1 - i] for i in uncertain
            )

        if schedule is None:
            b = max((j for j in range(3) if remain[j]), key=gain)
        else:
            b = schedule[size - 1]
            if not 0 <= b < 3 or not remain[b]:
                raise ValueError("Invalid schedule")
        packet_byte = get_byte(1 + b * k + (k - remain[b]))
        size, last = size + 1, b + 1
        remain[b] -= 1
        for i, h in enumerate(heads):
            scores[i] += (
                sum(h[1 + b * 8 + j] for j in range(8) if packet_byte & (1 << j))
                << remain[b]
            )


def hindsight(row, heads):
    """Minimum bytes for this interval test. Reads the full row, no online use."""
    k = int(max(row)).bit_length()
    # Vectorize all (k+1)^3 combinations of unread suffix lengths on this row.
    remaining = np.array(list(product(range(k + 1), repeat=3)))
    ok = np.ones(len(remaining), dtype=bool)
    for head in heads:
        lo = np.full(len(remaining), head[0], dtype=np.int64)
        hi = lo.copy()
        for b in range(3):
            w = np.asarray(head[1 + 8 * b : 9 + 8 * b], dtype=np.int64)
            r = np.arange(k + 1, dtype=np.int64)
            v = np.asarray(row[8 * b : 8 * b + 8], dtype=np.int64)
            base = ((v >> r[:, None]) << r[:, None]) @ w
            extra = (1 << r) - 1
            lo += (base + extra * w.clip(max=0).sum())[remaining[:, b]]
            hi += (base + extra * w.clip(min=0).sum())[remaining[:, b]]
        ok &= (lo > 0) | (hi <= 0)
    return int(1 + 3 * k - remaining[ok].sum(1).max())


def replay(labels, x):
    """Cost metrics are per record. Scientific metrics use equal letter weights."""
    y = gates(bits(labels))
    costs, demos, training = [], {}, {}
    fallback = 0
    disagreements = quant_changes = errors = 0
    for group, tr, te in splits(labels, (2, 4)):
        model = fit(x[tr], labels[tr], y[tr])
        heads = quantize(model)
        plans, training[group] = schedules(x[tr], heads)
        floating = decisions(model(x[te]))
        for i, j in enumerate(np.flatnonzero(te)):
            row = x[j].astype(np.int64)
            if not np.array_equal(row, x[j]):
                raise ValueError("Replay requires integer counts")
            packet = pack(row)
            baseline = dense(heads, row)
            pred, cost, trace = infer(reader(packet), heads, trace=True)
            fixed_pred, fixed, _ = infer(reader(packet), heads, policy="fixed")
            plan = plans.get(packet[0])
            fallback += int(plan is None)
            static_pred, static, _ = infer(
                reader(packet), heads, policy="fixed", schedule=plan
            )
            optimal = hindsight(row, heads)
            if (
                not optimal
                <= min(cost, fixed, static)
                <= max(cost, fixed, static)
                <= len(packet)
            ):
                raise RuntimeError("Byte accounting failed")
            disagreements += int(
                pred != baseline or fixed_pred != baseline or static_pred != baseline
            )
            quant_changes += int(baseline != tuple(floating[i]))
            wrong = pred != tuple(y[j])
            errors += int(wrong)
            costs.append((len(packet), fixed, cost, optimal, static))
            kind = (
                "fallback"
                if cost == len(packet)
                else ("early_wrong" if wrong else "early_right")
            )
            if kind not in demos or cost < demos[kind]["used"]:
                demos[kind] = dict(
                    group=group,
                    letter=str(labels[j]),
                    used=cost,
                    full=len(packet),
                    predicted=pred,
                    target=y[j].tolist(),
                    steps=trace,
                )
    if disagreements:
        raise RuntimeError("Early result disagrees with full integer evaluation")
    c = np.asarray(costs)
    names = ("full", "fixed", "adaptive", "hindsight", "trained")
    return dict(
        n=len(costs),
        scale=SCALE,
        disagreement=disagreements,
        quantization_changes=quant_changes,
        wrong_labels=errors,
        early=int(np.sum(c[:, 2] < c[:, 0])),
        means=dict(zip(names, c.mean(0).tolist())),
        totals=dict(zip(names, c.sum(0).tolist())),
        plans=training,
        fallback_unknown_width=fallback,
        p95=int(np.quantile(c[:, 2], 0.95, method="higher")),
        saved_fraction=float(1 - c[:, 2].sum() / c[:, 0].sum()),
        examples=demos,
    )
