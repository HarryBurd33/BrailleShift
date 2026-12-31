"""Offline checks for the decision exercise."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from brailleshift import scorecard
from verification import decision_lab as lab


class DecisionLabTests(unittest.TestCase):
    def test_blind_check_reports_only_mismatches(self):
        for fp, code, message in (
            ("908", 0, "All five 40 Hz holdout counts match."),
            ("907", 1, "Recheck fp"),
        ):
            with self.subTest(fp=fp), redirect_stdout(StringIO()) as output:
                status = lab.main(["--check", "541", "492", "59", fp, "878"])
                self.assertEqual(status, code)
                self.assertEqual(output.getvalue().strip(), message)

    def test_original_conflicts_swaps_and_costs(self):
        first = scorecard.load_rows(lab.ROOT / "decoding/predictions.csv")
        second = scorecard.load_rows(
            lab.ROOT / "replication/predictions.csv", replication=True
        )
        for rows, truth, costs, swaps in (
            (
                [r for r in first if r["split"] == "cube"],
                (5, 108, 131),
                (3459, 2442, 3178),
                None,
            ),
            (
                [r for r in first if r["split"] == "holdout"],
                (0, 0, 90),
                (1085, 1354, 855),
                (14, 18),
            ),
            (second, (0, 0, 120), (453, 686, 494), (0, 96)),
        ):
            with self.subTest(n=len(rows)):
                result = lab.recount(rows, 3)
                models = result["models"]
                direct = models["raw_direct"]
                self.assertEqual(direct["invalid"], sum(truth))
                neither, xor, both = truth
                self.assertEqual(
                    result["conflicts_by_truth"], {"00": neither, "10": xor, "01": both}
                )
                for arm, hits, delta in (
                    ("and_priority", both, neither + both - xor),
                    ("xor_priority", xor, 0),
                ):
                    self.assertEqual(models[arm]["invalid"], 0)
                    self.assertEqual(
                        models[arm]["joint_correct"], direct["joint_correct"] + hits
                    )
                    self.assertEqual(
                        models[arm]["xor_correct"], direct["xor_correct"] + delta
                    )
                for arm, cost in zip(("raw_direct", "raw_dots", "A_direct"), costs):
                    self.assertEqual(models[arm]["cost"], cost)
                if swaps:
                    self.assertEqual((result["v_swaps"], result["v_joint"]), swaps)
                self.assertNotIn("and_priority_xor", rows[0])

    def test_equal_cost_recounts_all_tables(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(lab.main(["--miss-cost", "1"]), 0)
        lines = output.getvalue().splitlines()
        costs = [
            int(line.split()[5]) for line in lines if line.startswith("raw_direct ")
        ]
        self.assertEqual(costs, [967, 423, 1473])


if __name__ == "__main__":
    unittest.main()
