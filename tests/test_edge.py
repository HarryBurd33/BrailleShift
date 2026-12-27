import itertools
import random
import unittest

from brailleshift import edge


def head(bias, weights):
    return (bias, *(weights.get(i, 0) for i in range(24)))


def exact_scores(row, heads):
    return tuple(h[0] + sum(w * x for w, x in zip(h[1:], row)) for h in heads)


def prefix_ranges(row, heads, remaining):
    lows = [x >> remaining[i // 8] << remaining[i // 8] for i, x in enumerate(row)]
    highs = [x + (1 << remaining[i // 8]) - 1 for i, x in enumerate(lows)]
    return tuple(
        (
            h[0] + sum(min(w * lo, w * hi) for w, lo, hi in zip(h[1:], lows, highs)),
            h[0] + sum(max(w * lo, w * hi) for w, lo, hi in zip(h[1:], lows, highs)),
        )
        for h in heads
    )


class EdgeTests(unittest.TestCase):
    def check_inference(self, row, heads):
        packet = edge.pack(row)
        source = edge.reader(packet)
        k = max(row).bit_length()
        self.assertEqual(packet[0], k)
        self.assertEqual(len(packet), 1 + 3 * k)
        scores = exact_scores(row, heads)
        expected = tuple(int(s > 0) for s in scores)
        self.assertEqual(edge.dense(heads, row), expected)
        optimal = edge.hindsight(row, heads)
        self.assertGreaterEqual(optimal, 1)
        if k <= 3:
            certified_costs = (
                len(packet) - sum(remaining)
                for remaining in itertools.product(range(k + 1), repeat=3)
                if all(
                    lo > 0 or hi <= 0 for lo, hi in prefix_ranges(row, heads, remaining)
                )
            )
            self.assertEqual(optimal, min(certified_costs))

        paths = {}
        for policy in ("adaptive", "fixed"):
            with self.subTest(policy=policy):
                offsets = []

                def get_byte(offset):
                    self.assertNotIn(offset, offsets)
                    self.assertIn(offset, range(len(packet)))
                    offsets.append(offset)
                    return source(offset)

                predicted, used, steps = edge.infer(get_byte, heads, policy, trace=True)
                self.assertEqual(predicted, expected)
                self.assertEqual(used, len(offsets))
                self.assertEqual(used, len(steps))
                self.assertLessEqual(optimal, used)
                self.assertEqual(offsets[0], 0)
                self.assertIsNone(steps[0]["block"])
                remaining = [k] * 3
                for i, step in enumerate(steps):
                    if i:
                        block, plane = divmod(offsets[i] - 1, k)
                        self.assertEqual(step["block"], block + 1)
                        self.assertEqual(plane, k - remaining[block])
                        if policy == "fixed":
                            self.assertEqual(block, (i - 1) % 3)
                        remaining[block] -= 1
                    self.assertEqual(step["bytes"], i + 1)
                    self.assertEqual(
                        step["ranges"], prefix_ranges(row, heads, remaining)
                    )
                    for score, (lo, hi) in zip(scores, step["ranges"]):
                        self.assertLessEqual(lo, score)
                        self.assertLessEqual(score, hi)
                    certified = all(lo > 0 or hi <= 0 for lo, hi in step["ranges"])
                    self.assertEqual(certified, i == used - 1)
                paths[policy] = offsets
        return paths

    def test_framing_and_plane_order(self):
        row = [0] * 24
        row[0], row[7], row[9], row[18], row[23] = 5, 2, 6, 3, 4
        packet = edge.pack(row)
        self.assertEqual(packet, bytes([3, 1, 128, 1, 2, 2, 0, 128, 4, 4]))
        source = edge.reader(packet)
        self.assertEqual(bytes(source(i) for i in range(len(packet))), packet)
        for invalid in (b"", b"\x11" + bytes(51), packet + bytes(1), b"\x00\x00"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                edge.reader(invalid)
        for size in range(1, len(packet)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                edge.reader(packet[:size])
        for invalid in ([0] * 23, [0] * 25, [-1] + [0] * 23, [65536] + [0] * 23):
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                edge.pack(invalid)

    def test_zero_maximum_and_exact_threshold(self):
        self.assertEqual(edge.pack([0] * 24), bytes(1))
        paths = self.check_inference([0] * 24, (head(0, {0: 3}), head(1, {23: -7})))
        self.assertEqual(paths, {"adaptive": [0], "fixed": [0]})

        row = [65535] * 24
        self.assertEqual(edge.pack(row), bytes([16]) + bytes([255]) * 48)
        paths = self.check_inference(row, (head(-65535, {0: 1}), head(65535, {0: -1})))
        self.assertEqual(paths["adaptive"], list(range(17)))
        fixed_planes = [
            1 + 16 * block + plane for plane in range(16) for block in range(3)
        ]
        self.assertEqual(paths["fixed"], [0, *fixed_planes[:-2]])

        weights = dict.fromkeys(range(24), -1)
        paths = self.check_inference(row, (head(24 * 65535, weights), head(0, {})))
        self.assertEqual(len(paths["adaptive"]), 49)
        self.assertEqual(len(paths["fixed"]), 49)

    def test_adaptive_priority_and_tie_order(self):
        row = [0] * 24
        row[8] = row[16] = 1
        paths = self.check_inference(row, (head(0, {16: 10}), head(0, {8: 1})))
        self.assertEqual(paths["adaptive"], [0, 2, 3])
        self.assertEqual(paths["fixed"], [0, 1, 2, 3])

    def test_random_counts_at_every_width(self):
        rng = random.Random(28791)
        for width in range(17):
            for trial in range(5):
                row = [rng.randrange(1 << width) for _ in range(24)]
                if width:
                    row[rng.randrange(24)] |= 1 << (width - 1)
                heads = []
                for _ in range(2):
                    weights = [rng.randint(-100, 100) for _ in row]
                    contribution = sum(w * x for w, x in zip(weights, row))
                    margin = rng.choice((0, -1, 1, -(1 << width), 1 << width))
                    heads.append((margin - contribution, *weights))
                with self.subTest(width=width, trial=trial):
                    self.check_inference(row, heads)


if __name__ == "__main__":
    unittest.main()
