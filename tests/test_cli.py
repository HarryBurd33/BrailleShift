"""Regression checks for Bristol report and replay command-line inputs."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brailleshift.__main__ import render

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example"


def snapshot(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


class CommandLine(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "source.json"
        self.destination = self.folder / "report"
        self.result = json.loads((EXAMPLE / "results.json").read_text(encoding="utf-8"))

    def run_command(self, *args):
        return subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def report(self, source):
        return self.run_command(
            "-m",
            "brailleshift",
            "report",
            "--source",
            source,
            "--out",
            self.destination,
        )

    def assert_clean_error(self, result, message):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_report_rejects_icub_results_and_preserves_existing_report(self):
        shutil.copytree(EXAMPLE, self.destination)
        before = snapshot(self.destination)
        result = self.report(ROOT / "icub" / "results.json")
        self.assert_clean_error(result, "invalid Bristol report")
        self.assertEqual(snapshot(self.destination), before)

    def test_report_rejects_missing_browser_fields(self):
        for path in (
            ("models", "response", "reference"),
            ("protocol", "quartets"),
            ("timing_ms", "D"),
            ("slot", "mean_delay"),
            ("edge", "examples", "early_wrong"),
        ):
            with self.subTest(path=path):
                parent = self.result
                for key in path[:-1]:
                    parent = parent[key]
                previous = parent.pop(path[-1])
                self.source.write_text(json.dumps(self.result), encoding="utf-8")
                parent[path[-1]] = previous
                self.assert_clean_error(self.report(self.source), ".".join(path))
                self.assertFalse(self.destination.exists())

    def test_report_preserves_all_existing_files_when_rendering_fails(self):
        shutil.copytree(EXAMPLE, self.destination)
        before = snapshot(self.destination)
        self.result["models"]["response"]["label"] = "Revised label"
        with patch(
            "brailleshift.__main__.comparison",
            side_effect=OSError("figure write failed"),
        ):
            with self.assertRaisesRegex(OSError, "figure write failed"):
                render(self.result, self.destination)
        self.assertEqual(snapshot(self.destination), before)

    def test_merged_replay_requires_verified_input(self):
        for present in (False, True):
            if present:
                (
                    self.folder / "three_organoid_24_channel_spike_counts.csv"
                ).write_bytes(b"altered")
            result = self.run_command(
                "verification/independent_replay.py", "--data", self.folder
            )
            self.assert_clean_error(
                result, "SHA-256" if present else "could not read merged counts"
            )

    def test_missing_tactile_archives_give_clean_errors(self):
        for name in ("icub", "decoding", "replication"):
            with self.subTest(name=name):
                result = self.run_command(
                    "-m", "brailleshift." + name, self.folder / "absent"
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn("absent", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_optional_audits_must_be_complete_if_present(self):
        from brailleshift.report_data import validate_report

        legacy = {**self.result, "audit": {"candidate_cube": 750}}
        validate_report(legacy)
        for field, partial in (
            ("trigger_timing", {"trials": 1300}),
            ("input_coverage", {"by_depth": [{"depth_mm": 0.4}]}),
        ):
            broken = {**legacy, "audit": {**legacy["audit"], field: partial}}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                render(broken, self.destination)
            self.assertFalse(self.destination.exists())

    def test_reject_out_of_range_report_values(self):
        bad = [
            (self.result["edge"], "early", 900),
            (self.result["models"]["response"]["held"], "xor", 2),
            (self.result["edge"]["examples"]["early_wrong"], "predicted", [2, 0]),
        ]
        for record, key, value in bad:
            old = record[key]
            record[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                render(self.result, self.destination)
            record[key] = old
        self.assertFalse(self.destination.exists())

    def test_report_can_read_and_replace_the_same_results_file(self):
        shutil.copytree(EXAMPLE, self.destination)
        before = snapshot(self.destination)
        result = self.report(self.destination / "results.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(snapshot(self.destination), before)

    def test_template_tokens_in_results_are_preserved_in_embedded_json(self):
        self.result["models"]["response"]["label"] = "Bristol ⊕ __DOTS__"
        render(self.result, self.destination)
        html = (self.destination / "index.html").read_text(encoding="utf-8")
        embedded = html.split('<script id="results" type="application/json">', 1)[1]
        self.assertEqual(json.loads(embedded.split("</script>", 1)[0]), self.result)

    def test_replay_rejects_missing_counts_and_invalid_scale_or_disagreement(self):
        edge = self.result["edge"]
        original = edge.copy()
        for key, value in (
            ("wrong_labels", None),
            ("quantization_changes", None),
            ("early", None),
            ("fallback_unknown_width", None),
            ("scale", 1),
            ("disagreement", 791),
            ("disagreement", False),
            ("totals", dict(original["totals"], extra=0)),
        ):
            with self.subTest(key=key, value=value):
                edge.update(original)
                if value is None:
                    del edge[key]
                else:
                    edge[key] = value
                self.source.write_text(json.dumps(self.result), encoding="utf-8")
                result = self.run_command(
                    "verification/independent_replay.py",
                    "--result",
                    self.source,
                    "--data",
                    self.folder / "absent",
                )
                self.assert_clean_error(result, f"edge.{key}")
                self.assertNotIn("Verified", result.stdout)
