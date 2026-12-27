"""Tests of the new split, regression controls and public decision record."""

import json
from fractions import Fraction
from pathlib import Path
from string import ascii_uppercase
import unittest

import numpy as np

from brailleshift.data import CUBE
from brailleshift.decoding import (
    check_plan,
    count_gates,
    decode,
    partitions,
    quadratic_scores,
    representations,
)
from brailleshift.model import DOTS, bits, fit, gates, splits
from brailleshift.records import read_predictions
from brailleshift.scorecard import (
    ARMS,
    HOLDOUT,
    load_rows,
    metrics,
    scorecard,
    validate,
    verdict,
)

ROOT = Path(__file__).resolve().parents[1]


class FitControls(unittest.TestCase):
    def test_held_letters_never_train_and_every_scan_scores_once(self):
        check_plan()
        labels = np.repeat(list(ascii_uppercase), 200)
        coverage = np.zeros(len(labels), dtype=int)
        for name, train, test in partitions(labels):
            self.assertEqual(set(labels[train]), set(CUBE) - set(name))
            self.assertEqual(set(labels[test]), set(name))
            self.assertEqual(test.sum(), 200 * len(name))
            self.assertFalse(set(labels[train]) & set(HOLDOUT))
            self.assertFalse((train & test).any())
            coverage[test] += 1
        np.testing.assert_array_equal(coverage, 1)
        with self.assertRaises(ValueError):
            list(partitions(labels[1:]))

    def test_ideal_dot_control_and_exact_ridge_scores(self):
        labels = np.repeat(list(CUBE), 4)
        ideal = bits(labels).astype(float)
        truth = gates(ideal.astype(int))
        for _, tr, te in splits(labels, (2, 4)):
            linear = fit(ideal[tr], labels[tr], truth[tr])(ideal[te])
            np.testing.assert_allclose(linear[:, 0], 0.5, rtol=0, atol=1e-14)
            cols = decode("raw", ideal[tr], labels[tr], ideal[te])
            for method in ("dots", "count", "quadratic"):
                np.testing.assert_array_equal(cols[f"raw_{method}_xor"], truth[te, 0])
            self.assertEqual(int(cols["raw_direct_xor"].sum()), 0)

    def test_kernel_matches_explicit_products_and_cannot_see_other_test_rows(self):
        labels = np.repeat(list("ABCF"), 10)
        rng = np.random.default_rng(13)
        train = rng.normal(loc=8, size=(40, 6))
        train[:, 0] = 5
        y = gates(bits(labels))
        test = rng.normal(loc=7, size=(12, 6))
        expected = fit(train, labels, y, quadratic=True)(test)
        actual = quadratic_scores(train, y, test)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
        poisoned = np.vstack((test, np.full((3, 6), 1e5)))
        np.testing.assert_allclose(
            quadratic_scores(train, y, poisoned)[:12], actual, rtol=0, atol=1e-10
        )

    def test_sorted_control_loses_order_but_preserves_each_sensor(self):
        x = np.random.default_rng(71).normal(size=(4, 51, 12))
        a, b = representations(x), representations(x[:, ::-1])
        self.assertFalse(np.array_equal(a["raw"], b["raw"]))
        np.testing.assert_array_equal(a["sorted"], b["sorted"])
        self.assertEqual(a["raw"].shape, a["sorted"].shape)
        np.testing.assert_array_equal(a["sorted"].reshape(x.shape), np.sort(x, axis=1))

    def test_count_thresholds_and_linear_identity(self):
        limits = np.array([0.5 + 1e-12, 0.5 + 2e-12, 1.5 + 1e-12, 1.5 + 2e-12])
        np.testing.assert_array_equal(
            count_gates(np.c_[limits, np.zeros(4)]), [[0, 0], [1, 0], [1, 0], [0, 1]]
        )
        labels = np.repeat(list(CUBE), 5)
        x = np.random.default_rng(17).normal(size=(len(labels), 8))
        b = bits(labels)
        y = gates(b)
        scores = fit(x, labels, y)(x)
        count = fit(x, labels, b.sum(1, keepdims=True))(x)
        np.testing.assert_allclose(scores @ [1, 2], count[:, 0], rtol=0, atol=1e-12)


class DecodingRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows(ROOT / "decoding/predictions.csv")
        cls.report = json.loads(
            (ROOT / "decoding/results.json").read_text(encoding="utf-8")
        )

    def test_every_summary_rebuilds_from_released_decisions(self):
        self.assertEqual(
            self.report, scorecard(self.rows, dict(duplicate_rows=0, shared_traces=0))
        )
        self.assertEqual(len(ARMS), 12)
        for split, n in (("cube", 3200), ("holdout", 2000)):
            section = self.report[split]
            self.assertEqual(sum(section["paired"].values()), n)
            for name, groups in section["dot_errors"].items():
                self.assertEqual(sum(groups.values()), n)
                m = section["models"][name + "_dots"]
                self.assertEqual(m["invalid"], 0)
                self.assertEqual(groups["neither"] + groups["both"], m["xor_correct"])

    def test_original_predictions_preserved_scan_by_scan(self):
        original = read_predictions(ROOT / "icub/predictions.csv")
        cube = [r for r in self.rows if r["split"] == "cube"]
        for before, after in zip(original, cube, strict=True):
            for field in ("letter", "group", "repetition", "xor_target", "and_target"):
                self.assertEqual(before[field], str(after[field]))
            for arm in ("A", "AD"):
                for gate in ("xor", "and"):
                    self.assertEqual(
                        int(before[f"{arm}_{gate}"]), after[f"{arm}_direct_{gate}"]
                    )

    def test_label_shift_exact_rule_and_single_letter_sensitivity(self):
        rows = [r for r in self.rows if r["split"] == "holdout"]
        self.assertEqual({r["letter"] for r in rows if r["xor_target"]}, set("VXY"))
        self.assertEqual(sum(r["and_target"] for r in rows), 1000)
        for letter in HOLDOUT:
            self.assertEqual(
                int("1" not in DOTS[letter]),
                int("2" in DOTS[letter] and "4" in DOTS[letter]),
            )
        self.assertFalse(self.report["verdict"]["passed"])
        self.assertEqual(self.report["verdict"]["gain"], -425)
        self.assertEqual(self.report["verdict"]["joint_correct"], 1030)
        extra = self.report["exploratory"]
        p = Fraction(*extra["positive_share_at_tie"])
        self.assertEqual(p, Fraction(912, 2249))
        self.assertEqual(p * Fraction(-191, 600) + (1 - p) * Fraction(304, 1400), 0)
        for c, gap in extra["balanced_gap_without"].items():
            remaining = [r for r in rows if r["letter"] != c]
            self.assertAlmostEqual(
                gap,
                metrics(remaining, "raw_dots")["balanced_xor"]
                - metrics(remaining, "raw_direct")["balanced_xor"],
            )
            self.assertEqual(gap > 0, c == "V")

    def test_decision_boundary_includes_exact_threshold(self):
        # Candidate has 60% positive and 50% negative recall. Direct is below chance.
        models = dict(
            raw_dots=dict(
                positives=600, negatives=1400, tp=360, tn=700, joint_correct=1000
            ),
            raw_direct=dict(positives=600, negatives=1400, tp=200, tn=600),
        )
        self.assertTrue(verdict(models)["passed"])
        models["raw_dots"]["joint_correct"] = 999
        self.assertFalse(verdict(models)["passed"])
        models["raw_dots"].update(joint_correct=1000, tp=359)
        self.assertFalse(verdict(models)["passed"])
        models["raw_dots"]["tp"] = 360
        models["raw_direct"].update(tp=301, tn=700)
        self.assertFalse(verdict(models)["passed"])

    def test_corruption_rejected(self):
        for patch in (
            dict(letter="B"),
            dict(repetition=1),
            dict(split="holdout"),
            dict(dot2=1),
            dict(raw_direct_xor=2),
            dict(AD_count_xor=1, AD_count_and=1),
            dict(raw_dot2=1 - self.rows[0]["raw_dot2"]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate([self.rows[0] | patch, *self.rows[1:]])
        with self.assertRaises(ValueError):
            validate(self.rows[:-1])
