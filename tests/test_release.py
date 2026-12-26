"""Check what readers can reproduce from the public example without fetching any data."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from statistics import mean

from brailleshift.__main__ import render
from brailleshift.data import MANIFEST
from verification.timing_bound import certificate, read_ranges

EXAMPLE = Path(__file__).resolve().parents[1] / "example"


class PublicExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((EXAMPLE / "results.json").read_text(encoding="utf-8"))

    def test_clean_render_reproduces_all_published_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            render(self.r, dest)
            expected = sorted(
                p.name for p in EXAMPLE.iterdir() if not p.name.startswith(".")
            )
            self.assertEqual(sorted(f.name for f in dest.iterdir()), expected)
            for name in expected:
                with self.subTest(name=name):
                    # Normalize line endings when Git checks out a Windows working tree.
                    self.assertEqual(
                        (EXAMPLE / name).read_text(encoding="utf-8"),
                        (dest / name).read_text(encoding="utf-8"),
                    )

    def test_summary_denominators_and_fold_means(self):
        self.assertEqual(self.r["audit"]["sha256"], MANIFEST)
        self.assertEqual(len(self.r["models"]), 12)
        for name, m in self.r["models"].items():
            with self.subTest(view=name):
                self.assertEqual(
                    [f["group"] for f in m["folds"]], self.r["protocol"]["quartets"]
                )
                self.assertEqual(sum(f["n"] for f in m["folds"]), m["n"])
                self.assertAlmostEqual(mean(m["seed_scores"]), m["seen"])
                for key in ("xor", "joint", "and_bal"):
                    self.assertAlmostEqual(
                        mean(f[key] for f in m["folds"]), m["held"][key]
                    )
                self.assertEqual(m["reference"]["total"], 6**4)
                self.assertAlmostEqual(m["reference"]["actual"], m["held"]["xor"])
        e = self.r["edge"]
        self.assertEqual(e["n"], self.r["models"]["response"]["n"])
        for name, total in e["totals"].items():
            self.assertAlmostEqual(total / e["n"], e["means"][name])
        self.assertLess(e["totals"]["full"] * 9, e["totals"]["hindsight"] * 10)

    def test_exact_timing_certificate_and_boundary_collision(self):
        ranges = read_ranges(EXAMPLE / "results.json")
        radius, (left, right), cuts, gaps = certificate(ranges)
        self.assertEqual(radius, Fraction(11, 5))
        self.assertEqual((left[1], right[1]), ("D", "E"))
        self.assertEqual(left[0] + radius, right[0] - radius)
        self.assertEqual(left[0] + radius, Fraction(23675, 1000))
        self.assertEqual(len(gaps), 8)
        for letter, (low, high) in ranges.items():
            slot = (ord(letter) - ord("A")) % 9
            if slot:
                self.assertGreaterEqual(low - cuts[slot - 1], radius)
            if slot < 8:
                self.assertGreaterEqual(cuts[slot] - high, radius)

    def test_touching_slot_intervals_fail_closed(self):
        bounds = read_ranges(EXAMPLE / "results.json")
        bounds["D"] = (bounds["D"][0], bounds["E"][0])
        with self.assertRaisesRegex(ValueError, "separated"):
            certificate(bounds)
