"""Offline controls for the independent 26-letter replay."""

from itertools import combinations_with_replacement
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from verification.independent_decoding import affine, compare, kernel, quadratic


class IndependentDecodingTests(unittest.TestCase):
    def test_dual_matches_explicit_monomials_with_free_intercept(self):
        def expand(x):
            pairs = combinations_with_replacement(range(x.shape[1]), 2)
            products = [x[:, i] * x[:, j] for i, j in pairs]
            return np.column_stack([x, *products])

        # Nonzero means expose an incorrectly penalized or missing intercept.
        rng = np.random.default_rng(293)
        train = rng.normal(loc=1, size=(18, 4))
        test = rng.normal(size=(7, 4))
        y = rng.normal(loc=2, size=(18, 2))
        np.testing.assert_allclose(
            kernel(train, test), expand(train) @ expand(test).T, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            quadratic(train, y, test),
            affine(expand(train), y, expand(test)),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_compare_allows_reordered_fields_but_requires_exact_rows(self):
        columns = dict(letter=["A", "B"], raw_dot2=[0, 1])
        good = "raw_dot2,letter\n0,A\n1,B\n"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text(good, encoding="utf-8")
            compare(columns, path)
            for bad in (
                good.replace("letter", "raw_dot2"),
                good.replace("1,B", "0,B"),
                good.replace("1,B", "0,A"),
                good.replace("1,B", "1"),
                good.replace("1,B\n", ""),
                good + "1,B\n",
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    path.write_text(bad, encoding="utf-8")
                    compare(columns, path)
