"""Synthetic software checks only. No robot recordings or empirical scores."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from verification import new_sessions as study

SCRIPT = Path(study.__file__)
HEADER = "session,slot,mask,raw_dot2,raw_dot4,raw_direct_xor,raw_direct_and,A_direct_xor,A_direct_and"


def fixture(bits):
    lines = [HEADER]
    for s, slot, m in study.schedule():
        predicted = bits(s, m, int(bool(m & 2)), int(bool(m & 8)))
        lines.append(",".join(map(str, (s, slot, m, *predicted))))
    return "\n".join(lines) + "\n"


class NewSessionsTests(unittest.TestCase):
    def test_locked_schedule_and_counterbalancing(self):
        output = subprocess.check_output(
            [sys.executable, SCRIPT, "schedule"], text=True
        )
        self.assertEqual(
            sha256(output.encode()).hexdigest(),
            "acf18ff91d2b1a45a27128c3738c2e54add54a190618dca0142fa4bc6ef000fe",
        )
        rows = list(study.schedule())
        self.assertEqual(len(rows), 512)
        quarters = Counter()
        for session in range(1, 9):
            pairs = [(slot, m) for s, slot, m in rows if s == session]
            self.assertEqual([slot for slot, _ in pairs], list(range(1, 65)))
            self.assertEqual({m for _, m in pairs}, set(range(64)))
            for q in range(4):
                masks = [m for slot, m in pairs if (slot - 1) // 16 == q]
                self.assertEqual(len({m & 23 for m in masks}), 16)
                self.assertEqual(
                    Counter(m & 40 for m in masks), {0: 4, 8: 4, 32: 4, 40: 4}
                )
                quarters.update((m, q) for m in masks)
        self.assertEqual(set(quarters.values()), {2})

    def test_cli_scores_conflicts_and_separates_new_patterns(self):
        data = fixture(lambda s, m, a, b: (a, b, 1, 1, 0, 0))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            path.write_text(data, encoding="utf-8")
            report = json.loads(
                subprocess.check_output([sys.executable, SCRIPT, "score", path])
            )
        self.assertIn("unverified", report["scope"])
        self.assertEqual(len(report["sessions"]), 8)
        for session in report["sessions"]:
            for group, n, pos, bases in (
                ("novel", 37, 21, 3),
                ("all_masks", 64, 32, 16),
            ):
                block = session[group]
                models = block["models"]
                self.assertEqual(models["raw_dots"]["joint_correct"], n)
                self.assertEqual(models["raw_direct"]["invalid"], n)
                self.assertEqual(models["raw_direct"]["joint"], 0)
                self.assertEqual(models["raw_direct"]["tp"], pos)
                self.assertEqual(models["raw_direct"]["balanced_xor"], 0.5)
                self.assertEqual(models["and_priority"]["invalid"], 0)
                self.assertEqual(models["and_priority"]["tn"], n - pos)
                self.assertEqual(block["matched_dot4"]["per_cell"], bases)
            self.assertEqual(
                session["novel"]["matched_dot4"]["backgrounds"], [4, 16, 20]
            )

    def test_candidate_requires_both_conditions_in_the_same_seven_sessions(self):
        for wins in (6, 7):

            def bits(s, m, a, b):
                if s <= wins:
                    return a, b, 0, 0, 0, 0
                if s == 7:
                    # Inversion preserves XOR. Miss three more positives for 18/37 joint.
                    if m in (2, 6, 8):
                        return 0, 0, 0, 0, 0, 0
                    return 1 - a, 1 - b, 0, 0, 0, 0
                return a, b, 0, 0, a ^ b, a & b

            result = study.score(StringIO(fixture(bits)))
            if wins == 6:
                novel = result["sessions"][6]["novel"]
                self.assertEqual(novel["models"]["raw_dots"]["joint_correct"], 18)
                self.assertGreater(novel["balanced_gain"], 0.05)
            self.assertFalse(result["sessions"][-1]["candidate_pass"])
            self.assertEqual(result["sessions"][-1]["novel"]["balanced_gain"], 0)
            self.assertEqual(
                result["decisions"]["candidate_pass"]["sessions_meeting_rule"], wins
            )
            self.assertEqual(result["decisions"]["candidate_pass"]["met"], wins == 7)

    def test_matched_comparison_uses_true_dot6_and_counts_sessions(self):
        def bits(s, m, a, b):
            drop = m == 44 or (m == 56 and s <= 7)
            return a, int((b and not drop) or m == 4), 0, 0, 0, 0

        report = study.score(StringIO(fixture(bits)))
        first, last = report["sessions"][0], report["sessions"][-1]
        matched = first["novel"]["matched_dot4"]
        self.assertEqual(matched["sensitivity_down"], 1)
        self.assertEqual(matched["sensitivity_up"], Fraction(1, 3))
        self.assertEqual(matched["fpr_down"], Fraction(1, 3))
        self.assertEqual(matched["fpr_up"], 0)
        self.assertEqual(first["all_masks"]["matched_dot4"]["sensitivity_gap"], -2 / 16)
        self.assertEqual(last["all_masks"]["matched_dot4"]["sensitivity_gap"], -1 / 16)
        self.assertFalse(last["sensitivity_loss"])
        self.assertEqual(
            report["decisions"]["sensitivity_loss"],
            dict(sessions_meeting_rule=7, required=7, met=True),
        )

    def test_reject_incomplete_reordered_and_malformed_rows(self):
        data = fixture(lambda *args: (0,) * 6)
        header, a, b, tail = data.split("\n", 3)
        for bad in (
            data[:-16],
            data + "\n",
            data + b,
            data.replace("raw_dot2", "raw_dot4"),
            "bad\n" + data,
            "\n".join((header, b, a, tail)),
            "\n".join((header, a, a, tail)),
        ):
            with self.assertRaises(ValueError):
                study.score(StringIO(bad))
        for row in (
            a + ",0",
            a[:-2],
            a[:-1] + '"',
            "0" + a,
            a.replace(",1,", ",2,", 1),
            "1,1,15,0,0,0,0,0,0",
            *[a[:-1] + v for v in ("", "True", "2", " 0", "0.0")],
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                study.score(StringIO("\n".join((header, row, b, tail))))
