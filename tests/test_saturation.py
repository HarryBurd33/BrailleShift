import unittest
from fractions import Fraction as F

from extensions.saturation import nominal, predict, separator


class SaturationTests(unittest.TestCase):
    def test_original_boundaries(self):
        delta = F(1, 100000)
        self.assertEqual(nominal(2, F(2, 3) - delta), (1, 1))
        self.assertEqual(nominal(2, F(2, 3)), (0, 1))
        self.assertEqual(nominal(1, F(7, 5) - delta), (1, 0))
        self.assertEqual(nominal(1, F(7, 5)), (0, 0))

    def test_corner_cases_at_exact_limit(self):
        lo, hi = F(3, 5), F(7, 5)
        a, b = separator(lo, hi)
        self.assertEqual((a, b), (F(5, 13), F(5, 312)))
        for m in range(3):
            for alpha in (lo, hi):
                for sign in (-1, 1):
                    y = m / (alpha + m) + sign * b * F(999, 1000)
                    self.assertEqual(predict(m, y, lo, hi), (m % 2, m // 2))
        negative_mean = (b + 2 / (lo + 2) + b) / 2
        self.assertEqual(negative_mean, 1 / (hi + 1) - b)
        self.assertEqual(predict(1, negative_mean, lo, hi), (0, 0))

    def test_no_separator_for_unit_width(self):
        for low in (F(1, 4), F(1), F(9, 2)):
            with self.assertRaises(ValueError):
                separator(low, low + 1)
            self.assertEqual(1 / ((low + 1) + 1), (2 / (low + 2)) / 2)
