"""Offline C/Python comparison with synthetic records at every supported width."""

import json
import os
import random
import shutil
import unittest
from statistics import quantiles

from native import benchmark as bench


def head(bias, *weights):
    return (bias, *weights, *((0,) * (24 - len(weights))))


class ExampleTests(unittest.TestCase):
    def test_report_from_raw_rounds(self):
        report = json.loads((bench.HERE / "example.json").read_text(encoding="utf-8"))
        times = report["round_ns"]
        self.assertEqual(len(times), report["rounds"])
        self.assertEqual(
            report["logical_bytes_per_pass"],
            dict(zip(bench.POLICIES, bench.EXPECTED_BYTES)),
        )
        count = report["records"] * report["passes_per_round"]

        def check(summary, values):
            quartiles = quantiles(values, n=4, method="inclusive")
            for name, value in zip(("q1", "median", "q3"), quartiles):
                self.assertAlmostEqual(summary[name], value)

        for policy in bench.POLICIES:
            check(report["ns_per_record"][policy], [t[policy] / count for t in times])
        check(
            report["adaptive_over_trained_time"],
            [t["adaptive"] / t["trained"] for t in times],
        )


@unittest.skipUnless(
    os.name == "posix" and shutil.which(bench.CC), "needs a POSIX C compiler"
)
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cls.enterClassContext(bench.library())

    def compare(self, row, heads, plans):
        packet, expected = bench.reference(row, heads, plans)
        with bench.prepare(self.lib, heads, plans) as ptr:
            for mode, code in enumerate(expected):
                with self.subTest(mode=mode):
                    self.assertEqual(
                        self.lib.bs_decode(ptr, packet, len(packet), mode), code
                    )
        return expected

    def test_all_widths_and_near_thresholds(self):
        rng = random.Random(431)
        for k in range(17):
            for margin in (-1, 0, 1):
                row = [rng.randrange(1 << k) for _ in range(24)]
                row[-1] = (1 << k) - 1
                heads = []
                for _ in range(2):
                    weights = [rng.randint(-100, 100) for _ in row]
                    bias = margin - sum(w * x for w, x in zip(weights, row))
                    heads.append(head(bias, *weights))
                order = [0, 1, 2] * k
                rng.shuffle(order)
                with self.subTest(k=k, margin=margin):
                    self.compare(row, heads, {k: order} if margin else {})

    def test_score_and_priority_limits(self):
        limit = 1 << 23
        bias = (1 << 63) - 1 - 65535 * limit
        row = [65535] * 24
        self.compare(row, (head(bias, limit), head(-bias, -limit)), {})
        both = head(-65534 * limit, limit)
        self.compare(row, (both, both), {16: (2, 1, 0) * 16})
        self.compare(row, (head(65535 * 24, *([-1] * 24)), head(0)), {})
        for bad in (
            head(bias + 1, limit),
            head(-bias - 1, -limit),
            head(0, limit, -1),
            head(0, -(1 << 63)),
            head(1 << 63),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                with bench.prepare(self.lib, (bad, head(0)), {}):
                    pass

    def test_adaptive_tie_uses_first_block_for_either_head(self):
        # Equal gain for blocks 0 and 1. Only block 0 proves a positive score.
        tied = head(0, 1, *([0] * 7), 1)
        row = [1] + [0] * 23
        for heads, expected in (((tied, head(0)), 9), ((head(0), tied), 10)):
            codes = self.compare(row, heads, {})
            self.assertEqual(codes[2], expected)  # header + one plane

    def test_adaptive_ignores_newly_resolved_head(self):
        # Initial normalized gains are 0.90, 0.64 and 0.46. After block 0
        # resolves XOR, AND needs block 2. Still counting XOR would pick 1.
        zeros = [0] * 7
        heads = (head(0, 7, *zeros, 3), head(-20, 20, *zeros, 34, *zeros, 46))
        row = [1, *zeros, 0, *zeros, 1, *zeros]
        codes = self.compare(row, heads, {})
        self.assertEqual(codes, [19, 19, 15])  # both decisions positive

    def test_reject_bad_plans_and_frames(self):
        heads = (head(1), head(0))
        for order in ((0, 1), (0, 1, 1), (0, 1, 3)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                with bench.prepare(self.lib, heads, {1: order}):
                    pass
        with bench.prepare(self.lib, heads, {}) as ptr:
            for packet in (b"", b"\x11" + bytes(51), b"\x01" + bytes(2), bytes(2)):
                for mode in range(3):
                    self.assertEqual(
                        self.lib.bs_decode(ptr, packet, len(packet), mode), 0
                    )
            self.assertEqual(self.lib.bs_decode(ptr, None, 1, 0), 0)
            self.assertEqual(self.lib.bs_decode(ptr, bytes(1), 1, 3), 0)

    def test_batch_checksum_and_fallback(self):
        heads = (head(0, 1), head(0))
        with bench.prepare(self.lib, heads, {1: (2, 1, 0)}) as ptr:
            # Width one resolves at the last scheduled plane. At unseen width
            # two, round robin and adaptive resolve after the first plane.
            packets = (b"\x01\x01\0\0", b"\x02\x01" + bytes(5))
            rows = (bench.Trial * 2)(*(bench.Trial(ptr, p, len(p)) for p in packets))
            expected = [(17, 29), (17, 9), (9, 9)]
            for mode, codes in enumerate(expected):
                _, checksum = bench.measure(self.lib, rows, mode, codes, passes=5)
                self.assertEqual(checksum, 5 * (257 * codes[0] + codes[1]))
            report = bench.benchmark(self.lib, rows, expected, passes=5)
            self.assertGreater(report["model_bytes"], 3 * 256 * 2 * 4)
            self.assertEqual(len(report["round_ns"]), 15)
            for times in report["round_ns"]:
                self.assertEqual(tuple(times), bench.POLICIES)
                self.assertTrue(
                    all(isinstance(t, int) and t >= 0 for t in times.values())
                )
