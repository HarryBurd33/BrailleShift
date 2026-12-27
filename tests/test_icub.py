import unittest

import numpy as np

from brailleshift.icub import arms, features, verdict
from brailleshift.model import bits, decisions, fit, gates, splits


class FeatureTests(unittest.TestCase):
    def test_weighted_times_and_inactive_channels(self):
        scans = np.full((2, 51, 12), 7, dtype=np.int16)
        scans[0, 1:3, 0] += 2
        scans[0, 50, 11] += 4
        amplitudes, times, global_time, relative = features(scans)

        expected_amplitudes = np.zeros((2, 12))
        expected_amplitudes[0, [0, 11]] = 4
        expected_times = np.zeros((2, 12))
        expected_times[0] = 650
        expected_times[0, [0, 11]] = [50, 1250]
        expected_relative = np.zeros((2, 12))
        expected_relative[0, [0, 11]] = [-600, 600]

        np.testing.assert_array_equal(amplitudes, expected_amplitudes)
        np.testing.assert_array_equal(times, expected_times)
        np.testing.assert_array_equal(global_time, [[650], [0]])
        np.testing.assert_array_equal(relative, expected_relative)

    def test_offset_keeps_relative_times_and_inactive_scan_fixed(self):
        scans = np.random.default_rng(70).normal(size=(4, 51, 12))
        scans[0] = 0
        scans[1, :, 3] = 5
        amplitudes, times, global_time, relative = features(scans)
        for offset in (-100, 100):
            with self.subTest(offset=offset):
                shifted_a, shifted_t, shifted_g, shifted_d = features(
                    scans, offset_ms=offset
                )
                np.testing.assert_array_equal(shifted_a, amplitudes)
                np.testing.assert_allclose(shifted_g[1:], global_time[1:] + offset)
                np.testing.assert_allclose(shifted_t[1:], times[1:] + offset)
                np.testing.assert_allclose(shifted_d, relative, atol=1e-10)
                np.testing.assert_array_equal(shifted_g[0], [0])
                np.testing.assert_array_equal(shifted_t[0], np.zeros(12))
                self.assertEqual(shifted_t[1, 3], shifted_g[1, 0])

    def test_rejects_bad_shapes_and_nonfinite_input(self):
        for shape in ((51, 12), (2, 50, 12), (2, 51, 11), (2, 51, 12, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                features(np.zeros(shape))
        scans = np.zeros((2, 51, 12))
        for bad in (np.nan, np.inf, -np.inf):
            scans[-1, -1, -1] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                features(scans)

    def test_feature_arms_follow_scan_rows_and_use_locked_permutation(self):
        rng = np.random.default_rng(234)
        scans = rng.normal(size=(6, 51, 12))
        amplitudes, times, global_time, relative = features(scans)
        permutation = np.random.default_rng(752).permutation(12)
        expected = {
            "A": amplitudes,
            "G": global_time,
            "AT": np.column_stack([amplitudes, times]),
            "AD": np.column_stack([amplitudes, relative]),
            "AD_perm": np.column_stack([amplitudes, relative[:, permutation]]),
        }
        observed = arms(scans)
        self.assertEqual(observed.keys(), expected.keys())
        order = [4, 1, 3, 4, 0]
        subset = arms(scans[order])
        alone = arms(scans[1:2])
        for name, matrix in expected.items():
            with self.subTest(arm=name):
                np.testing.assert_array_equal(observed[name], matrix)
                np.testing.assert_array_equal(subset[name], matrix[order])
                np.testing.assert_array_equal(alone[name], matrix[1:2])

    def test_permuting_timing_channels_preserves_held_out_predictions(self):
        labels = np.repeat(list("ABCDEFGHKLMNOPQR"), 4)
        scans = np.random.default_rng(54).normal(size=(len(labels), 51, 12))
        matrix = arms(scans)
        dots = bits(labels)
        targets = np.column_stack([gates(dots), dots])
        for group, train, test in splits(labels, (2, 4)):
            with self.subTest(group=group):
                scores = []
                for name in ("AD", "AD_perm"):
                    x = matrix[name]
                    predict = fit(x[train], labels[train], targets[train])
                    scores.append(predict(x[test]))
                np.testing.assert_allclose(scores[0], scores[1], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(
                    decisions(scores[0]), decisions(scores[1])
                )


def counts(groups, joint):
    return {"xor_correct": sum(groups), "joint_correct": joint, "groups": groups}


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.totals = {
            "AD_perm": counts([480, 480, 401, 399], 1436),
            "AT": counts([400, 400, 399, 399], 1500),
            "G": counts([400, 400, 400, 399], 1500),
            "A": counts([400, 400, 400, 400], 1500),
            "AD": counts([480, 480, 401, 399], 1436),
        }

    def test_all_three_pass_criteria_allow_their_exact_limits(self):
        result = verdict(self.totals)
        self.assertEqual(result["baseline"], "A")
        self.assertEqual(result["wins"], 3)
        self.assertTrue(result["passed"])

    def test_each_failed_requirement_blocks_the_verdict(self):
        for description, groups, joint, wins in (
            ("159 extra XOR successes", [479, 480, 401, 399], 1436, 3),
            ("two group wins and one tie", [481, 480, 400, 399], 1436, 2),
            ("65 lost joint successes", [480, 480, 401, 399], 1435, 3),
        ):
            with self.subTest(requirement=description):
                totals = dict(self.totals, AD=counts(groups, joint))
                result = verdict(totals)
                self.assertEqual(result["wins"], wins)
                self.assertFalse(result["passed"])

    def test_strongest_baseline_and_ties_use_locked_priority(self):
        self.totals["G"] = counts([400] * 4, 1501)
        self.totals["AT"] = counts([400] * 4, 1502)
        self.assertEqual(verdict(self.totals)["baseline"], "A")

        self.totals["A"] = counts([399] * 4, 1700)
        self.assertEqual(verdict(self.totals)["baseline"], "G")
        self.totals["AT"] = counts([401] * 4, 1400)
        result = verdict(self.totals)
        self.assertEqual(result["baseline"], "AT")
        self.assertEqual(result["wins"], 2)
        self.assertFalse(result["passed"])

    def test_classifier_threshold_ties_go_to_zero(self):
        threshold = 0.500000000001
        scores = [np.nextafter(threshold, 0), threshold, np.nextafter(threshold, 1)]
        np.testing.assert_array_equal(decisions(np.asarray(scores)), [0, 0, 1])
