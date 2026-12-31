"""The offline report must not certify a supplied audit by echoing it."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from brailleshift.dashboard import decoder_study
from brailleshift.scorecard import check_scan_audit

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"duplicate_rows": 0, "shared_traces": 0}


class ScanAuditTests(unittest.TestCase):
    def test_rejects_ambiguous_and_inconsistent_counts(self):
        for repetitions in (100, 200):
            check_scan_audit(CLEAN, repetitions=repetitions)
            for audit in (
                None,
                [],
                {},
                {"duplicate_rows": 0},
                {**CLEAN, "other": 0},
                *(
                    {**CLEAN, k: bad}
                    for k in CLEAN
                    for bad in (-1, 0.0, False, "0", 999999)
                ),
                {"duplicate_rows": 26 * repetitions, "shared_traces": 0},
                {"duplicate_rows": 11 * repetitions, "shared_traces": 11 * repetitions},
                {"duplicate_rows": 26 * repetitions - 1, "shared_traces": 2},
                {"duplicate_rows": 1, "shared_traces": 2},
            ):
                with self.subTest(repetitions=repetitions, audit=audit):
                    with self.assertRaisesRegex(ValueError, "audit"):
                        check_scan_audit(audit, repetitions=repetitions)

    def test_originals_pass_but_tampered_metadata_fails_in_both_studies(self):
        for name in ("decoding", "replication"):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                copyfile(ROOT / name / "predictions.csv", folder / "predictions.csv")
                src = (ROOT / name / "results.json").read_text(encoding="utf-8")
                report = json.loads(src)
                output = folder / "results.json"

                def render(text):
                    output.write_text(text, encoding="utf-8")
                    return decoder_study(folder, repeat=name == "replication")

                self.assertEqual(render(src)["audit"], CLEAN)
                for bad in (
                    {**CLEAN, "duplicate_rows": -1},
                    {**CLEAN, "shared_traces": 999999},
                    {"duplicate_rows": 1, "shared_traces": 1},
                ):
                    with self.assertRaisesRegex(ValueError, "audit"):
                        render(json.dumps({**report, "audit": bad}))
                with self.assertRaisesRegex(ValueError, "Duplicate field"):
                    render(src.replace('"audit":', '"audit": null, "audit":', 1))
                with self.assertRaisesRegex(ValueError, "disagree"):
                    render(src.replace('"passed": false', '"passed": 0', 1))
                del report["audit"]
                with self.assertRaisesRegex(ValueError, "audit"):
                    render(json.dumps(report))
