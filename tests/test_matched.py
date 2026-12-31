"""Offline checks of the exploratory four-letter refits."""

import json
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from brailleshift import matched
from brailleshift.model import bits
from brailleshift.scorecard import pair

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "matched"


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = matched.load_rows(RELEASE / "predictions.csv")
        cls.report = json.loads((RELEASE / "results.json").read_text(encoding="utf-8"))

    def test_disjoint_families_and_training_complements(self):
        matched.check_plan()
        for count in (100, 200):
            labels = np.repeat(list(ascii_uppercase), count)
            reps = np.tile(np.arange(count), 26)
            coverage = np.zeros(len(labels), dtype=int)
            for block, family, train, test in matched.partitions(labels, reps, count):
                self.assertEqual(set(labels[train]), set(ascii_uppercase) - set(family))
                self.assertEqual(set(labels[test]), set(family))
                self.assertEqual(train.sum(), 22 * count)
                self.assertTrue((train ^ test).all())
                coverage[test] += 1
                varied = (4, 6) if block == "matched" else (2, 4)
                fixed = sorted(set(range(1, 7)) - set(varied))
                np.testing.assert_array_equal(
                    bits(family, varied), [[0, 0], [1, 0], [0, 1], [1, 1]]
                )
                self.assertEqual(len(np.unique(bits(family, fixed), axis=0)), 1)
            np.testing.assert_array_equal(
                coverage, np.isin(labels, list("KMUXONZYABCFEHDG"))
            )
            reps[1] = 0
            with self.assertRaises(ValueError):
                list(matched.partitions(labels, reps, count))

    def test_resolve_only_impossible_pairs(self):
        for direct in ((0, 0), (0, 1), (1, 0), (1, 1)):
            fixed = matched.resolve(*direct)
            conflict = direct == (1, 1)
            self.assertEqual(
                pair(fixed, "and_priority"), (0, 1) if conflict else direct
            )
            self.assertEqual(
                pair(fixed, "xor_priority"), (1, 0) if conflict else direct
            )

    def test_rebuild_from_all_decisions_and_reject_corrupt_files(self):
        audit = dict(
            duplicate_rows=0,
            shared_traces=dict.fromkeys(("KMUX", "ONZY", "ABCF", "EHDG"), 0),
        )
        rebuilt = matched.scorecard(self.rows, {40: audit, 100: audit})
        self.assertEqual(self.report, rebuilt)
        self.assertEqual((len(self.rows), len(matched.PREDICTIONS)), (4800, 12))
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ("results.json", "predictions.csv", "NOTICE.txt"):
                with self.subTest(name=name):
                    matched.publish(path, self.rows, rebuilt, matched.NOTICE)
                    matched.compare_release(RELEASE, path)
                    (path / name).write_text("corrupt", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, name):
                        matched.compare_release(RELEASE, path)
        for invalid in (-1, False, 1, 999999):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "audit"),
            ):
                matched.scorecard(
                    self.rows, {40: audit, 100: audit | dict(duplicate_rows=invalid)}
                )

    def test_invalid_rows(self):
        first = self.rows[0]
        for patch in (
            dict(repetition=1),
            dict(family="ONZY"),
            dict(dot6=1),
            dict(raw_dot4=2),
            dict(raw_dots_and=1 - first["raw_dots_and"]),
            dict(and_priority_xor=1 - first["and_priority_xor"]),
            dict(xor_priority_and=1 - first["xor_priority_and"]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                matched.validate([first | patch, *self.rows[1:]])
        with self.assertRaises(ValueError):
            matched.validate(self.rows[:-1])

    def test_sensitivity_and_false_alarms_by_true_dot6(self):
        for hz, expected in (
            ("40", ((197, 179, 144, 112), (188, 172, 37, 62), (385, 351, 181, 174))),
            ("100", ((100, 99, 0, 14), (100, 100, 91, 1), (200, 199, 91, 15))),
        ):
            result = self.report["archives"][hz]["matched"]
            self.assertEqual(result["lower_in_both"], hz == "40")
            families = result["dot4_by_family"]
            for i, group in enumerate(
                (families["KMUX"], families["ONZY"], result["dot4_pooled"])
            ):
                n = (200 if hz == "40" else 100) * (2 if i == 2 else 1)
                d, u, df, uf = expected[i]
                for state, tp, fp in (("down", d, df), ("up", u, uf)):
                    self.assertEqual(
                        group[state],
                        dict(
                            positives=n,
                            negatives=n,
                            tp=tp,
                            fp=fp,
                            sensitivity=tp / n,
                            fpr=fp / n,
                        ),
                    )
                self.assertAlmostEqual(group["sensitivity_gap"], (u - d) / n)
        with self.assertRaises(ValueError):
            matched.dot4(self.rows[:200])

    def test_conflict_outcomes_account_for_all_paired_changes(self):
        for hz, block, neither, xor, both in (
            ("40", "matched", 3, 52, 0),
            ("40", "balanced", 0, 41, 64),
            ("100", "matched", 0, 1, 0),
            ("100", "balanced", 0, 36, 61),
        ):
            summary = self.report["archives"][hz][block]
            self.assertEqual(
                summary["conflicts_by_truth"], {"00": neither, "10": xor, "01": both}
            )
            models = summary["models"]
            self.assertEqual(set(models), set(matched.ARMS))
            direct = models["raw_direct"]
            self.assertEqual(direct["invalid"], neither + xor + both)
            for m in models.values():
                self.assertEqual(m["positives"], m["negatives"])
                self.assertAlmostEqual(m["xor"], m["balanced_xor"])
            for policy, dx, dj in (
                ("and_priority", neither + both - xor, both),
                ("xor_priority", 0, xor),
            ):
                self.assertEqual(models[policy]["invalid"], 0)
                self.assertEqual(
                    models[policy]["xor_correct"], direct["xor_correct"] + dx
                )
                self.assertEqual(
                    models[policy]["joint_correct"], direct["joint_correct"] + dj
                )
        for single in (self.rows[0], self.rows[200]):
            for m in matched.pooled([single])["models"].values():
                self.assertNotIn("balanced_xor", m)
