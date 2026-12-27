import unittest
from itertools import combinations, product

import numpy as np

from brailleshift.data import CUBE, PARAMS, audit_merged, counts, regions
from brailleshift.experiment import encode, stress
from brailleshift.model import (
    DOTS,
    PAIRS,
    PRIMARY,
    balanced_reference,
    bits,
    decisions,
    equal_count_check,
    evaluate,
    fit,
    quartets,
    splits,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(list(CUBE), 4)
        self.x = bits(self.labels, (2, 3, 4, 5)).astype(float)

    def test_braille_and_quartets(self):
        first = ("1", "12", "14", "145", "15", "124", "1245", "125", "24", "245")
        second = tuple("".join(sorted(dots + "3")) for dots in first)
        self.assertEqual(
            tuple(DOTS.values()),
            first + second + ("136", "1236", "2456", "1346", "13456", "1356"),
        )
        self.assertEqual(PAIRS, tuple(combinations((2, 3, 4, 5), 2)))
        order = [[0, 0], [1, 0], [0, 1], [1, 1]]
        for pair in PAIRS:
            with self.subTest(pair=pair):
                other = sorted({2, 3, 4, 5} - set(pair))
                groups = quartets(pair)
                self.assertCountEqual("".join(groups), CUBE)
                for group, background in zip(groups, order, strict=True):
                    np.testing.assert_array_equal(bits(group, pair), order)
                    np.testing.assert_array_equal(bits(group, other), [background] * 4)

    def test_folds_partition_rows_and_hold_out_whole_letters(self):
        for pair in PAIRS:
            for seed in (None, 752):
                with self.subTest(pair=pair, seed=seed):
                    folds = list(splits(self.labels, pair, seed))
                    self.assertEqual(len(folds), 4)
                    np.testing.assert_array_equal(sum(test for _, _, test in folds), 1)
                    for name, train, test in folds:
                        np.testing.assert_array_equal(train, ~test)
                        self.assertEqual(test.sum(), 16)
                        if seed is None:
                            self.assertEqual(set(self.labels[test]), set(name))
                            self.assertTrue(
                                set(self.labels[train]).isdisjoint(self.labels[test])
                            )
                        else:
                            self.assertCountEqual(self.labels[test], CUBE)

    def test_each_letter_has_one_sixteenth_weight(self):
        labels = self.labels
        targets = (labels[:, None] == np.array(list(CUBE))).astype(float)
        duplicate = np.tile(np.flatnonzero(labels == "A"), 17)
        order = np.r_[np.arange(len(labels)), duplicate]
        x = np.zeros((len(labels), 1))
        for idx in (np.arange(len(labels)), order):
            scores = fit(x[idx], labels[idx], targets[idx])(x)
            np.testing.assert_allclose(scores, 1 / 16)
        varying = self.x + np.tile([-0.3, 0.0, 0.2, 0.4], 16)[:, None]
        baseline = fit(varying, labels, targets)(varying)
        reweighted = fit(varying[order], labels[order], targets[order])(varying)
        np.testing.assert_allclose(reweighted, baseline, atol=1e-12)

    def test_ideal_bits_xor_needs_interaction(self):
        linear, folds = evaluate(self.labels, self.x)
        quadratic, _ = evaluate(self.labels, self.x, quadratic=True)
        self.assertEqual(linear["xor"], 0.5)
        self.assertTrue(all(fold["xor"] == 0.5 for fold in folds))
        self.assertEqual(quadratic["xor"], 1.0)
        self.assertEqual(linear["logic_joint"], 1.0)

    def test_additive_and_count_features_have_zero_equal_count_contrast(self):
        count = self.x.sum(axis=1) + 1
        mix = np.array([[2, 4], [3, -1], [5, 0], [1, -3]])
        features = np.column_stack([self.x @ mix, count, count**3])
        self.assertAlmostEqual(
            equal_count_check(self.labels, features)["contrast"], 0.0
        )

    def test_exact_reference_matches_direct_fits(self):
        x = np.random.default_rng(70).normal(size=(len(self.labels), 3))
        balanced = list(
            product(*(list(combinations(group, 2)) for group in quartets()))
        )
        folds = list(splits(self.labels, PRIMARY))
        accuracies = []
        for choice in balanced:
            target = np.isin(
                self.labels, [letter for pair in choice for letter in pair]
            )
            correct = np.empty(len(target), dtype=bool)
            for _, train, test in folds:
                predictor = fit(x[train], self.labels[train], target[train, None])
                correct[test] = decisions(predictor(x[test]))[:, 0] == target[test]
            accuracies.append(correct.mean())
        reference = balanced_reference(self.labels, x)
        observed = evaluate(self.labels, x)[0]["xor"]
        self.assertEqual(reference["total"], 1296)
        self.assertEqual(reference["actual"], observed)
        self.assertEqual(
            reference["at_least"], np.count_nonzero(np.array(accuracies) >= observed)
        )
        np.testing.assert_allclose(
            [reference["q05"], reference["median"], reference["q95"]],
            np.quantile(accuracies, [0.05, 0.5, 0.95]),
        )

    def test_per_row_offset_invariance(self):
        e = (
            np.random.default_rng(81)
            .integers(0, 100, size=(len(self.labels), 8, 4))
            .astype(float)
        )
        offset = np.arange(len(e))[:, None]
        shifted = e.copy()
        shifted[:, :, 3] += offset
        for name in ("relative", "no_time", "products"):
            with self.subTest(name=name):
                np.testing.assert_allclose(encode(shifted, name), encode(e, name))
                self.assertEqual(stress(self.labels, shifted, name), 0.0)
        np.testing.assert_allclose(
            encode(shifted, "delay") - encode(e, "delay"), offset
        )


class AuditTests(unittest.TestCase):
    def test_reject_duplicate_neural_key(self):
        row = {"braille_letter": "A", "trigger": "1", "channel_40_spike_count": "0"}
        self.assertEqual(counts([row], 40, 1), {("A", 1): (0,)})
        with self.assertRaisesRegex(ValueError, "Duplicate neural key"):
            counts([row, row], 40, 1)

    def test_distinguish_measured_zero_from_absent_source(self):
        zero, active = (0,) * 8, (1,) * 8
        measured, absent = ("A", 1), ("A", 2)
        merged = {key: active + zero + active for key in (measured, absent)}
        parts = [
            {measured: active, absent: active},
            {measured: zero},
            {measured: active, absent: active},
        ]
        kept, exclusions = audit_merged(merged, parts)
        self.assertEqual(kept, {measured: merged[measured]})
        self.assertEqual(
            exclusions, [{"letter": "A", "trigger": 2, "absent_blocks": [2]}]
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit_merged({measured: merged[measured]}, parts)
        with self.assertRaisesRegex(
            ValueError, "Nonzero block without matching source"
        ):
            audit_merged({**merged, absent: active * 3}, parts)
        with self.assertRaisesRegex(ValueError, "Mismatched block"):
            audit_merged({**merged, measured: active * 3}, parts)

    def test_input_regions_reject_duplicate_and_absence_and_parse_blank(self):
        rows = [
            dict.fromkeys(PARAMS, "0")
            | {
                "braille_letter": "A",
                "trial_index": "0",
                "stimulation_region_index": str(i),
            }
            for i in range(8)
        ]
        rows[1][PARAMS[0]] = ""
        ((key, sample),) = regions(reversed(rows))
        self.assertEqual(key, ("A", 0))
        self.assertEqual(sample[0], (0.0,) * 4)
        self.assertTrue(np.isnan(sample[1][0]))
        with self.assertRaisesRegex(ValueError, "Expected 8 regions"):
            list(regions(rows[:-1]))
        with self.assertRaisesRegex(ValueError, "Duplicate input region"):
            list(regions(rows + rows[:1]))
