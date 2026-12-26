"""Small problems admit an independent brute-force proof of the scheduler."""

import unittest
from itertools import permutations

import numpy as np

from brailleshift.edge import dense, infer, pack, reader
from brailleshift.schedule import best_order, schedules


class ScheduleTests(unittest.TestCase):
    def test_optimum_against_every_interleaving(self):
        rng = np.random.default_rng(410)
        for k in (0, 1, 2):
            x = rng.integers(0, 1 << k, (12, 24))
            x[:, 0] = (1 << k) - 1
            heads = (
                (3, *map(int, rng.integers(-6, 7, 24))),
                (-8, *map(int, rng.integers(-7, 8, 24))),
            )

            def full_cost(order):
                cost = 0
                for row in x:
                    result, n, _ = infer(reader(pack(row)), heads, schedule=order)
                    self.assertEqual(result, dense(heads, row))
                    cost += n - 1
                return cost, order

            possibilities = set(permutations([0, 1, 2] * k))
            self.assertEqual(len(possibilities), [1, 6, 90][k])
            optimum = min(full_cost(order) for order in possibilities)
            self.assertEqual(best_order(x, heads, k), optimum)

    def test_unknown_width_and_rejections(self):
        x = np.full((7, 24), 31)
        heads = ((-29, *([1] * 24)), (0, *([-1] * 24)))
        orders, log = schedules(x, heads)
        self.assertEqual(log["5"]["paths"], 756756)
        self.assertEqual(log["5"]["states"], 216)
        self.assertNotIn(6, orders)
        packet = pack([32] * 24)
        a = infer(reader(packet), heads, "fixed", True, orders.get(packet[0]))
        self.assertEqual(a, infer(reader(packet), heads, "fixed", True))
        for rows, width in ((x, 4), (x[:, :12], 5), (-x, 5)):
            with self.assertRaises(ValueError):
                best_order(rows, heads, width)
