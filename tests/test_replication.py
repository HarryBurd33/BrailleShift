"""Offline checks of the second recording set, locked criteria and published tables."""

import json
from pathlib import Path
from string import ascii_uppercase
import unittest

import numpy as np

from brailleshift import replication
from brailleshift.data import CUBE
from brailleshift.scorecard import HOLDOUT, load_rows, validate, verdict
from verification.reproduce import verify_archive


ROOT = Path(__file__).resolve().parents[1]


class ReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows(ROOT / "replication/predictions.csv", replication=True)
        cls.result = json.loads(
            (ROOT / "replication/results.json").read_text(encoding="utf-8")
        )

    def test_partition_and_plan(self):
        replication.check_plan()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_archive(b"unrecognized V2 input", v2=True)
        labels = np.repeat(list(ascii_uppercase), 100)
        reps = np.tile(np.arange(100), 26)
        tr, te = replication.split(labels, reps)
        self.assertEqual(set(labels[tr]), set(CUBE))
        self.assertEqual(set(labels[te]), set(HOLDOUT))
        self.assertTrue((tr ^ te).all())
        reps[1] = 0
        with self.assertRaises(ValueError):
            replication.split(labels, reps)

    def test_public_scorecard_and_key_coverage(self):
        rebuilt = replication.scorecard(
            self.rows, dict(duplicate_rows=0, shared_traces=0)
        )
        self.assertEqual(rebuilt, self.result)
        self.assertEqual(len(rebuilt["holdout"]["models"]), 4)
        self.assertEqual(len(self.rows), 1000)
        for patch in (
            dict(letter="J"),
            dict(repetition=1),
            dict(dot4=0),
            dict(raw_dots_and=1 - self.rows[0]["raw_dots_and"]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate([self.rows[0] | patch, *self.rows[1:]], replication=True)

    def test_direction_and_integer_boundary(self):
        d = self.result["verdict"]
        self.assertEqual(
            (d["candidate"], d["direct"], d["denominator"]), (2546, 2871, 4200)
        )
        self.assertEqual(
            (d["ordinary_gain"], d["gain"], d["joint_correct"]), (141, -325, 698)
        )
        self.assertTrue(d["reversal"])
        self.assertFalse(d["passed"])
        models = dict(
            raw_dots=dict(
                positives=300, negatives=700, tp=180, tn=350, joint_correct=500
            ),
            raw_direct=dict(positives=300, negatives=700, tp=150, tn=350),
        )
        self.assertTrue(verdict(models, 100)["passed"])
        models["raw_dots"]["joint_correct"] -= 1
        self.assertFalse(verdict(models, 100)["passed"])
        with self.assertRaises(ValueError):
            verdict(models, 200)

    def test_posthoc_sensitivity_under_class_and_letter_reweighting(self):
        extra = self.result["exploratory"]
        self.assertEqual(extra["positive_share_at_tie"], [984, 2293])
        gaps = extra["balanced_gap_without"]
        self.assertEqual([c for c in gaps if gaps[c] > 0], ["X"])
        self.assertAlmostEqual(gaps["X"], ((96 - 185) / 200 + (620 - 292) / 700) / 2)

    def test_failure_moves_to_different_letters(self):
        dots4 = [r["letter"] for r in self.rows if r["dot4"] != r["raw_dot4"]]
        self.assertEqual(
            {k: dots4.count(k) for k in set(dots4)}, {"W": 100, "X": 98, "Y": 100}
        )
        dot2 = [r for r in self.rows if r["dot2"] != r["raw_dot2"]]
        self.assertEqual(len(dot2), 24)
        for letter, n in zip("VXY", (96, 2, 0), strict=True):
            hits = sum(
                r["raw_dots_xor"] == r["xor_target"]
                for r in self.rows
                if r["letter"] == letter
            )
            self.assertEqual(n, hits)
