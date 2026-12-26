"""Reconcile the published iCub release without the source archive or model code."""

import csv
import json
import unittest
from collections import Counter
from math import fsum
from pathlib import Path
from statistics import mean

ICUB = Path(__file__).resolve().parents[1] / "icub"
LETTERS = "ABCDEFGHKLMNOPQR"
PRIMARY = "24"
ARMS = ("A", "G", "AT", "AD", "AD_perm")
FOLDS = {
    "24": ("ABCF", "KLMP", "EHDG", "ORNQ"),
    "23": ("ABKL", "CFMP", "EHOR", "DGNQ"),
    "25": ("ABEH", "KLOR", "CFDG", "MPNQ"),
    "34": ("AKCM", "BLFP", "EODN", "HRGQ"),
    "35": ("AKEO", "BLHR", "CMDN", "FPGQ"),
    "45": ("ACED", "BFHG", "KMON", "LPRQ"),
}
COUNTS = ("n", "xor_correct", "joint_correct", "invalid")


def read_rows(filename):
    with (ICUB / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def gate_bits(row, arm):
    return tuple(int(row[f"{arm}_{gate}"]) for gate in ("xor", "and"))


def measure(rows, arm):
    xor = joint = invalid = 0
    carry_hits = Counter()
    carry_counts = Counter()
    for row in rows:
        target = (
            int(row["xor_target"]),
            int(row["and_target"]),
        )
        decision = gate_bits(row, arm)
        xor += decision[0] == target[0]
        joint += decision == target
        invalid += decision == (1, 1)
        carry_hits[target[1]] += decision[1] == target[1]
        carry_counts[target[1]] += 1
    return {
        "n": len(rows),
        "xor_correct": xor,
        "joint_correct": joint,
        "invalid": invalid,
        "xor": xor / len(rows),
        "joint": joint / len(rows),
        "and_bal": mean(carry_hits[c] / count for c, count in carry_counts.items()),
    }


class PublicICub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((ICUB / "results.json").read_text(encoding="utf-8"))
        cls.rows = read_rows("predictions.csv")
        cls.folds = {
            (row["pair"], row["arm"], row["group"]): row
            for row in read_rows("scores.csv")
        }
        cls.letters = {
            (row["arm"], row["letter"]): row for row in read_rows("letters.csv")
        }

    def assert_metrics(self, expected, published):
        for key, value in expected.items():
            if key in COUNTS:
                self.assertEqual(value, int(published[key]), key)
            else:
                self.assertAlmostEqual(value, float(published[key]), places=12, msg=key)

    def test_primary_predictions_and_aggregates(self):
        plan = self.results["plan"]
        self.assertEqual(
            (plan["pair"], plan["letters"], plan["per_letter"], plan["groups"]),
            ([2, 4], LETTERS, 200, list(FOLDS[PRIMARY])),
        )
        identities = [(row["letter"], int(row["repetition"])) for row in self.rows]
        self.assertEqual(
            identities, [(letter, rep) for letter in LETTERS for rep in range(200)]
        )
        self.assertEqual(self.results["n"], len(self.rows))
        targets = {
            letter: (group, xor, carry)
            for group in FOLDS[PRIMARY]
            for letter, (xor, carry) in zip(group, ("00", "10", "10", "01"))
        }
        for row in self.rows:
            self.assertEqual(
                (row["group"], row["xor_target"], row["and_target"]),
                targets[row["letter"]],
            )
            self.assertTrue(
                all(bit in (0, 1) for arm in ARMS for bit in gate_bits(row, arm))
            )
            self.assertEqual(gate_bits(row, "AD"), gate_bits(row, "AD_perm"))

        self.assertEqual(len(read_rows("letters.csv")), len(ARMS) * len(LETTERS))
        self.assertEqual(
            set(self.letters), {(arm, letter) for arm in ARMS for letter in LETTERS}
        )
        for arm in ARMS:
            self.assert_metrics(
                measure(self.rows, arm), self.results["pairs"][PRIMARY][arm]
            )
            for group in FOLDS[PRIMARY]:
                with self.subTest(arm=arm, group=group):
                    rows = [row for row in self.rows if row["group"] == group]
                    self.assert_metrics(
                        measure(rows, arm), self.folds[PRIMARY, arm, group]
                    )
            for letter in LETTERS:
                with self.subTest(arm=arm, letter=letter):
                    rows = [row for row in self.rows if row["letter"] == letter]
                    metrics = measure(rows, arm)
                    metrics["and_accuracy"] = metrics.pop("and_bal")
                    self.assert_metrics(metrics, self.letters[arm, letter])

    def test_fold_coverage_and_totals_for_all_pairs(self):
        expected = {
            (p, a, g) for p, groups in FOLDS.items() for a in ARMS for g in groups
        }
        self.assertEqual(len(read_rows("scores.csv")), len(expected))
        self.assertEqual(set(self.folds), expected)
        self.assertEqual(set(self.results["pairs"]), set(FOLDS))
        self.assertEqual(sorted(self.results["permutation"]), list(range(12)))
        self.assertNotEqual(self.results["permutation"], list(range(12)))
        for pair, groups in FOLDS.items():
            self.assertEqual("".join(sorted("".join(groups))), LETTERS)
            totals = self.results["pairs"][pair]
            self.assertEqual(set(totals), set(ARMS))
            self.assertEqual(totals["AD"], totals["AD_perm"])
            for group in groups:
                candidate = self.folds[pair, "AD", group]
                self.assert_metrics(
                    {
                        key: float(candidate[key])
                        for key in (*COUNTS, "xor", "joint", "and_bal")
                    },
                    self.folds[pair, "AD_perm", group],
                )
            for arm, total in totals.items():
                with self.subTest(pair=pair, arm=arm):
                    rows = [self.folds[pair, arm, group] for group in groups]
                    self.assertEqual([int(row["n"]) for row in rows], [800] * 4)
                    self.assertEqual(
                        [int(row["xor_correct"]) for row in rows], total["groups"]
                    )
                    for row in rows:
                        self.assertAlmostEqual(
                            float(row["xor"]), int(row["xor_correct"]) / 800
                        )
                        self.assertAlmostEqual(
                            float(row["joint"]), int(row["joint_correct"]) / 800
                        )
                    for field in COUNTS:
                        self.assertEqual(
                            sum(int(row[field]) for row in rows), total[field]
                        )
                    for field in ("xor", "joint", "and_bal"):
                        self.assertAlmostEqual(
                            mean(float(row[field]) for row in rows), total[field]
                        )

    def test_primary_verdict_and_failure_trace(self):
        plan = self.results["plan"]
        totals = self.results["pairs"][PRIMARY]
        baseline = max(
            plan["baseline_priority_for_exact_ties"],
            key=lambda a: totals[a]["xor_correct"],
        )
        candidate, reference = totals["AD"], totals[baseline]
        xor_gain = candidate["xor_correct"] - reference["xor_correct"]
        joint_gain = candidate["joint_correct"] - reference["joint_correct"]
        wins = sum(a > b for a, b in zip(candidate["groups"], reference["groups"]))
        self.assertEqual(
            self.results["verdict"],
            {
                "baseline": baseline,
                "xor_gain": xor_gain,
                "joint_gain": joint_gain,
                "wins": wins,
                "passed": xor_gain >= plan["min_net_xor_correct"]
                and wins >= plan["min_group_wins"]
                and joint_gain >= -plan["max_net_joint_lost"],
            },
        )

        trace = self.results["failure"]
        row = next(row for row in self.rows if row["AD_xor"] != row["xor_target"])
        for key in ("letter", "group", "repetition"):
            self.assertEqual(str(trace[key]), row[key])
        self.assertEqual(
            trace["target"], [int(row["xor_target"]), int(row["and_target"])]
        )
        self.assertEqual(tuple(trace["decision"]), gate_bits(row, "AD"))
        self.assertEqual(len(trace["base"]), 2)
        self.assertEqual(len(trace["scores"]), 2)
        for key in ("features", "training_mean", "terms"):
            self.assertEqual(len(trace[key]), 24)
        for term in trace["terms"]:
            self.assertEqual(len(term), 2)
        for gate, score in enumerate(trace["scores"]):
            recovered = fsum(
                [trace["base"][gate], *(term[gate] for term in trace["terms"])]
            )
            self.assertAlmostEqual(recovered, score, delta=1e-9)
            self.assertEqual(score > plan["threshold"], trace["decision"][gate])
