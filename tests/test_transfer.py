"""Verify the frozen cross-set experiment without raw archives."""

import json
from pathlib import Path
from string import ascii_uppercase
import unittest

import numpy as np

from brailleshift import transfer
from brailleshift.data import CUBE
from brailleshift.model import decisions

ROOT = Path(__file__).resolve().parents[1]


class FrozenTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = transfer.read_transfer(ROOT / "transfer/predictions.csv")
        cls.report = json.loads(
            (ROOT / "transfer/results.json").read_text(encoding="utf-8")
        )

    def test_rebuild_and_reconcile_all_printed_results(self):
        result = transfer.summarize(self.rows)
        self.assertEqual(result, self.report)
        self.assertEqual(len(result["comparisons"]), 8)
        doc = (ROOT / "docs/frozen-transfer.md").read_text(encoding="utf-8")
        for key, m in result["comparisons"].items():
            src, _, dst, _, arm = key.split("_")
            self.assertEqual(m["shortfall"], src != dst)
            gap = "—" if src == dst else f"−{-100 * m['balanced_gap']:.2f}"
            cells = [
                f"{src} → {dst}",
                arm.capitalize(),
                f"{m['positive_recall']:.2%}",
                f"{m['negative_recall']:.2%}",
                f"{m['balanced_xor']:.2%}",
                gap,
                f"{m['joint']:.2%}",
                f"{m['predicted_positive']:,}/{m['n']:,}",
            ]
            self.assertIn("| " + " | ".join(cells) + " |", doc)

    def test_cross_set_failure_of_intermediate_predictions(self):
        calls = self.report["positive_calls"]
        self.assertEqual(calls["40_to_100"]["A_dot4"], 0)
        self.assertEqual(calls["100_to_40"]["A_dot2"], 0)
        self.assertEqual(calls["40_to_40"]["A_direct_and"], 0)
        self.assertEqual(calls["40_to_100"]["A_direct_and"], 0)
        self.assertEqual(calls["100_to_40"]["A_direct_and"], 2)
        for direction, other in (("40_to_100", "A_dot2"), ("100_to_40", "A_dot4")):
            self.assertEqual(calls[direction]["A_dots_and"], 0)
            self.assertEqual(calls[direction]["A_dots_xor"], calls[direction][other])

    def test_only_source_training_rows_can_affect_predictions(self):
        rng = np.random.default_rng(97)
        letters = np.repeat(list(ascii_uppercase), 4)
        x = rng.normal(size=(len(letters), 12))
        x[:, 3] = 11
        test = rng.normal(size=(31, 12))
        model = transfer.freeze(x, letters)
        expected = model(test)
        x[~np.isin(letters, list(CUBE))] = 1e9
        np.testing.assert_array_equal(transfer.freeze(x, letters)(test), expected)
        shifted = np.vstack([test, np.full_like(test, 1e5)])
        np.testing.assert_allclose(model(shifted)[: len(test)], expected, atol=1e-12)
        pred = decisions(expected)
        transfer.cross_check(x, letters, test, pred)
        pred[0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "Independent"):
            transfer.cross_check(x, letters, test, pred)

    def test_reject_bad_keys_corrupt_local_controls_and_invalid_logic(self):
        row = self.rows[0]
        for patch in (
            {"test_hz": 100},
            {"letter": "W"},
            {"A_direct_and": 1 - row["A_direct_and"]},
            {"A_direct_xor": 2},
            {"repetition": 2},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                transfer.summarize([row | patch, *self.rows[1:]])
        last = self.rows[-1]
        self.assertEqual(last["test_hz"], 100)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            transfer.summarize(self.rows[:-1])
        cross = next(
            i for i, x in enumerate(self.rows) if x["train_hz"] != x["test_hz"]
        )
        altered = self.rows.copy()
        altered[cross] = altered[cross] | {"A_dot4": 1 - altered[cross]["A_dot4"]}
        with self.assertRaisesRegex(ValueError, "logic"):
            transfer.summarize(altered)
