"""Exercise release checks on damaged copies, without downloading the archive."""

import csv
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from brailleshift.records import read_predictions
from verification.independent_icub import compare
from verification.reproduce import compare_tables

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "icub"


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class RecordTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "predictions.csv"

    def assert_cli_failure(self, script, args, status, message):
        run = subprocess.run(
            [sys.executable, ROOT / "verification" / script, *args],
            capture_output=True,
            text=True,
            cwd=self.folder,
            timeout=10,
        )
        self.assertEqual(run.returncode, status, run.stderr)
        self.assertIn(message, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        self.assertEqual(run.stdout, "")

    def test_bad_local_zip_is_rejected_before_replay(self):
        path = self.folder / "damaged archive.zip"
        path.write_bytes(b"PK")
        self.assert_cli_failure("reproduce.py", ["--archive", path], 1, "SHA-256")
        for script in ("audit_icub.py", "independent_icub.py"):
            with self.subTest(script=script):
                self.assert_cli_failure(script, [path], 1, "SHA-256")

    def test_duplicate_replacing_a_missing_scan_fails_in_paired_cli(self):
        rows = read_predictions(RELEASE / self.path.name)
        rows[0]["repetition"] = rows[1]["repetition"]
        write_rows(self.path, rows)
        self.assert_cli_failure("paired.py", [self.path], 2, "duplicate scan")

    def test_rejects_missing_rows_bad_targets_and_corrupt_bits(self):
        row = read_predictions(RELEASE / self.path.name)[0]
        for changes, error in (
            ({}, "3200 unique scans"),
            ({"letter": "Z"}, "unexpected scan"),
            ({"repetition": "200"}, "unexpected scan"),
            ({"group": "KLMP"}, "wrong group"),
            ({"and_target": "1"}, "targets"),
            ({"A_and": "2"}, "binary"),
            ({"AD_perm_xor": "0"}, "AD_perm"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, error),
            ):
                write_rows(self.path, [row | changes])
                read_predictions(self.path)

    def test_rejects_ambiguous_or_ragged_csv(self):
        heading, row = (
            (RELEASE / self.path.name).read_text(encoding="utf-8").splitlines()[:2]
        )
        for contents in (
            heading.replace("G_xor", "A_xor"),
            heading + "\n" + row + ",0",
            heading + "\n" + row.rsplit(",", 1)[0],
            heading + '\n"unterminated',
        ):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.path.write_text(contents, encoding="utf-8")
                read_predictions(self.path)

    def test_predictions_must_agree_with_report(self):
        summary = json.loads((RELEASE / "results.json").read_text(encoding="utf-8"))
        rows = read_predictions(RELEASE / self.path.name, summary)
        rows[0]["AD_xor"] = rows[0]["AD_perm_xor"] = "0"
        write_rows(self.path, rows)
        with self.assertRaisesRegex(ValueError, "AD xor_correct"):
            read_predictions(self.path, summary)

    def test_fold_swap_preserving_every_pooled_metric_fails(self):
        # The pair 23 G rows have identical AND accuracy and invalid counts.
        with (RELEASE / "scores.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        first, second, *_ = [r for r in rows if (r["pair"], r["arm"]) == ("23", "G")]
        for name in ("joint_correct", "joint"):
            first[name], second[name] = second[name], first[name]
        write_rows(self.folder / "scores.csv", rows)
        with self.assertRaisesRegex(ValueError, "scores.csv.*ABKL.*joint_correct"):
            compare_tables(self.folder, RELEASE)

    def test_letter_rates_allow_only_roundoff_and_require_unique_rows(self):
        for filename in ("predictions.csv", "scores.csv"):
            shutil.copyfile(RELEASE / filename, self.folder / filename)
        with (RELEASE / "letters.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        path = self.folder / "letters.csv"
        rows[0]["and_accuracy"] = "0.9900000000000001"
        write_rows(path, rows)
        compare_tables(RELEASE, self.folder)
        for value in ("0.989", "nan", "inf"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "and_accuracy"),
            ):
                rows[0]["and_accuracy"] = value
                write_rows(path, rows)
                compare_tables(RELEASE, self.folder)
        rows[0] = rows[1]
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "duplicate row"):
            compare_tables(RELEASE, self.folder)

    def test_independent_fit_checks_all_fold_fields(self):
        path = self.folder / "scores.csv"
        metrics = dict(
            n=4,
            xor_correct=2,
            joint_correct=1,
            xor=0.5,
            joint=0.25,
            and_bal=0.5,
            invalid=1,
        )
        row = dict(pair="24", arm="G", group="ABCF", **metrics)
        for name in metrics:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                write_rows(path, [row | {name: "0"}])
                compare({("24", "G", "ABCF"): metrics}, path)
