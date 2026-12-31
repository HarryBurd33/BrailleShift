"""Synthetic arithmetic and build checks. No physical energy measurements."""

import io
import os
import shutil
import subprocess
import unittest

from native import benchmark as bench
from native import embedded, energy


@unittest.skipUnless(
    os.name == "posix" and shutil.which(bench.CC), "needs a POSIX C compiler"
)
class EmbeddedTests(unittest.TestCase):
    def test_static_model_reload_and_corrupt_answer(self):
        folds = []
        totals = [0, 0, 0]
        for k in (0, 1, 5, 16):
            heads = [(1 - k, 1, *([0] * 23)), (k, -1, *([0] * 23))]
            plans = {k: (2, 1, 0) * k}
            records = [
                bench.reference([value] + [0] * 23, heads, plans)
                for value in (0, (1 << k) - 1)
            ]
            for _, codes in records:
                for i, code in enumerate(codes):
                    totals[i] += code >> 2
            folds.append((heads, plans, records))
        self.assertEqual(embedded.host_check(embedded.header(folds)), (8, *totals, 36))
        _, last_codes = records[-1]
        last_codes[2] ^= 1  # change only the expected adaptive XOR bit
        with self.assertRaises(subprocess.CalledProcessError):
            embedded.host_check(embedded.header(folds))


HEADER = "time_s,voltage_v,current_a,marker\n"


def trace(widths):
    """One sample per second at half a watt, with long unmarked gaps."""
    rows = [HEADER]
    timestamp = 0
    for width in widths:
        for high in [0, 0, 0] + [1] * width:
            rows.append(f"{timestamp},2,0.25,{high}\n")
            timestamp += 1
    rows.append(f"{timestamp},2,0.25,0\n")
    return io.StringIO("".join(rows))


class EnergyTests(unittest.TestCase):
    def test_irregular_sampling_and_interpolated_edges(self):
        # W(t) = t over [1, 6] seconds yields (36 - 1) / 2 joules.
        stream = io.StringIO(HEADER + "0,2,0,0\n2,2,1,1\n4,2,2,1\n8,2,4,0\n")
        self.assertEqual(list(energy.windows(stream, 4)), [(5, 17.5, 2)])

    def test_paired_ratios_use_rotating_order_and_all_four_folds(self):
        widths = [2, 3, 5] * 4 + [7, 8, 2] * 4 + [3, 2, 10] * 4
        result = energy.analyze(trace(widths), rounds=3, passes=7, max_gap_s=1)
        self.assertEqual(result["records_per_policy_per_round"], 791 * 7)
        self.assertEqual(result["min_high_samples"], 2)
        self.assertEqual(
            [r["joules"] for r in result["rounds"]],
            [
                {"full": 4, "trained": 6, "adaptive": 10},
                {"full": 4, "trained": 14, "adaptive": 16},
                {"full": 4, "trained": 20, "adaptive": 6},
            ],
        )
        self.assertAlmostEqual(result["median_adaptive_over_trained_energy"], 8 / 7)
        self.assertAlmostEqual(
            result["median_seconds_per_record"]["trained"], 28 / (791 * 7)
        )
        self.assertAlmostEqual(
            result["median_joules_per_record"]["trained"], 14 / (791 * 7)
        )

    def test_invalid_or_incomplete_captures(self):
        for invalid in (
            "time_s,current_a,voltage_v,marker\n",
            HEADER + "0,1,1,1\n",
            HEADER + "0,1,1,0\n1,1,1,1\n",
            HEADER + "0,1,1,0\n1,1,1,1\n2,1,1,0\n",
            HEADER + "0,1,1,0\n0,1,1,0\n",
            HEADER + "0,1,1,0\n2,1,1,0\n",
            HEADER + "nan,1,1,0\n",
            HEADER + "0,inf,1,0\n",
            HEADER + "0,1,-1,0\n",
            HEADER + "0,1,1,2\n",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(energy.windows(io.StringIO(invalid), 1))
        for count in (0, 11, 13):
            with self.subTest(count=count), self.assertRaises(ValueError):
                energy.analyze(trace([3] * count), rounds=1, passes=1, max_gap_s=1)

    def test_reject_invalid_configuration(self):
        for rounds, passes, gap in ((0, 1, 1), (1, -1, 1), (1, 1, float("nan"))):
            with self.assertRaises(ValueError):
                energy.analyze(
                    trace([3] * 12), rounds=rounds, passes=passes, max_gap_s=gap
                )
