"""Offline checks for the 100 Hz replay, using synthetic inputs only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from verification.independent_v2 import compare, dual, metrics


class IndependentV2Tests(unittest.TestCase):
    def test_dual_matches_augmented_least_squares(self):
        # Wide, rank-deficient design with a free intercept and held-out shift.
        rng = np.random.default_rng(207)
        n, p = 11, 17
        train = rng.normal(loc=4, size=(n, p))
        train[:, 0] = 2
        train[:, 1] *= 1e-12
        train[:, 2] = train[:, 3]
        test = rng.normal(loc=-3, size=(5, p))
        y = rng.normal(loc=2, size=(n, 4))
        mean, scale = train.mean(axis=0), train.std(axis=0)
        scale[:2] = 1
        x = np.column_stack(((train - mean) / scale, np.ones(n)))
        design = np.vstack((x, np.sqrt(0.1 * n) * np.eye(p, p + 1)))
        response = np.vstack((y, np.zeros((p, 4))))
        coef = np.linalg.lstsq(design, response, rcond=None)[0]
        expected = ((test - mean) / scale) @ coef[:-1] + coef[-1]
        np.testing.assert_allclose(
            dual(train, y, test), expected, atol=1e-11, rtol=1e-11
        )

    def test_correct_xor_can_have_an_invalid_joint_decision(self):
        result = metrics(
            dict(
                xor_target=np.array([1, 0, 0]),
                and_target=np.array([0, 1, 0]),
                direct_xor=np.array([1, 0, 0]),
                direct_and=np.array([1, 1, 0]),
            ),
            "direct",
        )
        self.assertEqual((result.tp, result.tn, result.balanced), (1, 2, 13))
        np.testing.assert_array_equal(result.invalid, [True, False, False])
        np.testing.assert_array_equal(result.joint, [False, True, True])

    def test_compare_rejects_changed_keys_decisions_shape_and_order(self):
        columns = dict(letter=["I", "J"], repetition=[0, 0], raw_dot4=[1, 0])
        header = "letter,repetition,raw_dot4\n"
        good = header + "I,0,1\nJ,0,0\n"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text(good, encoding="utf-8")
            compare(columns, path)
            for bad in (
                good.replace("letter", "repetition"),
                good.replace("I,0", "I,1"),
                good.replace("I,0,1", "I,0,0"),
                good.replace("J,0,0", "J,0"),
                header + "J,0,0\nI,0,1\n",
                header + "I,0,1\n",
                good + "J,0,0\n",
            ):
                with self.subTest(csv=bad), self.assertRaises(ValueError):
                    path.write_text(bad, encoding="utf-8")
                    compare(columns, path)
