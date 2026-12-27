"""Exactly optimize a fixed block order on the training records for each width."""

from functools import lru_cache
from math import factorial

import numpy as np


def best_order(rows, heads, k):
    """Return (training payload bytes excluding headers, fixed block sequence).

    r is a triple of remaining depths. Every path to r has exposed the same
    information. Because intervals nest, unresolved records there pay one byte
    to take ANY next step. The recurrence minimizes this sum over all paths.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if not 0 <= k <= 16 or not len(rows) or rows.shape[1:] != (24,):
        raise ValueError("Expected rows of one known width")
    if (rows < 0).any() or any(int(x).bit_length() != k for x in rows.max(axis=1)):
        raise ValueError("Input widths must match the schedule")
    # Compute each block's contributions for every possible prefix length.
    planes = np.arange(k + 1, dtype=np.int64)
    residual = (1 << planes) - 1
    tables = []
    for head in heads:
        blocks = []
        for b in range(3):
            values = rows[:, 8 * b : 8 * b + 8]
            weights = np.asarray(head[1 + 8 * b : 9 + 8 * b], dtype=np.int64)
            prefix = (values[None, :, :] >> planes[:, None, None]) << planes[
                :, None, None
            ]
            base = prefix @ weights
            low = base + residual[:, None] * weights.clip(max=0).sum()
            high = base + residual[:, None] * weights.clip(min=0).sum()
            blocks.append((low, high))
        tables.append((head[0], blocks))

    def unresolved(r):
        active = np.zeros(len(rows), dtype=bool)
        for bias, blocks in tables:
            lo = bias + sum(blocks[b][0][r[b]] for b in range(3))
            hi = bias + sum(blocks[b][1][r[b]] for b in range(3))
            active |= (lo <= 0) & (hi > 0)
        return int(active.sum())

    @lru_cache(None)
    def solve(r):
        if not any(r):
            return 0, ()
        candidates = []
        for b in range(3):
            if r[b]:
                nxt = list(r)
                nxt[b] -= 1
                cost, path = solve(tuple(nxt))
                candidates.append((cost, (b,) + path))
        cost, path = min(candidates)
        return unresolved(r) + cost, path

    return solve((k, k, k))


def schedules(rows, heads):
    widths = np.array([int(v).bit_length() for v in rows.max(1)])
    mapping, log = {}, {}
    for k in sorted(set(widths.tolist())):
        subset = rows[widths == k]
        minimum, sequence = best_order(subset, heads, k)
        mapping[k] = sequence
        log[str(k)] = dict(
            n=len(subset),
            paths=factorial(3 * k) // factorial(k) ** 3,
            states=(k + 1) ** 3,
            minimum_plane_bytes=minimum,
            order="".join(str(b + 1) for b in sequence),
        )
    return mapping, log
