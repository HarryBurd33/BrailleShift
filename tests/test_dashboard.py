"""Check the public report, its numeric claims and reusable verification tools."""

import csv
import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree

from brailleshift.dashboard import build
from brailleshift.icub import check_plan
from brailleshift.icub_figure import comparison
from verification.reproduce import verify_archive

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "icub"


class DashboardChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((PUBLIC / "results.json").read_text(encoding="utf-8"))

    def test_plan_and_tampered_download(self):
        self.assertEqual(check_plan(), self.data["plan"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_archive(b"unrecognized archive")

    def test_dashboard_and_paired_counts(self):
        page = build(ROOT / "example", PUBLIC)
        self.assertEqual(page, (ROOT / "docs/index.html").read_text(encoding="utf-8"))
        embedded = page.split('id="icub-data">')[1].split("</script>", 1)[0]
        data = json.loads(embedded)
        paired = data.pop("paired")
        self.assertEqual(data, self.data)
        self.assertEqual(set(paired), {"A", "G", "AT"})
        for name, counts in paired.items():
            self.assertEqual(set(counts), set(data["plan"]["letters"]))
            a, b, won, lost = (sum(col) for col in zip(*counts.values()))
            self.assertEqual(a, data["pairs"]["24"]["AD"]["xor_correct"])
            self.assertEqual(b, data["pairs"]["24"][name]["xor_correct"])
            self.assertEqual(won - lost, a - b)
        self.assertEqual(sum(row[2] for row in paired["G"].values()), 769)
        self.assertEqual(sum(row[3] for row in paired["G"].values()), 781)

    def test_dashboard_embeds_every_scan_on_both_devices(self):
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        self.assertEqual(page.count("<h1"), 1)
        embedded = page.split('id="decode-data">')[1].split("</script>", 1)[0]
        studies = json.loads(embedded)
        for key, name in [("original", "decoding"), ("replication", "replication")]:
            d = studies[key]
            columns, traces = d.pop("trace_columns"), d.pop("traces")
            directory = ROOT / name
            expected = json.loads(
                (directory / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(expected, d)
            self.assertEqual(sum(map(len, traces.values())), expected["n"])
            with (directory / "predictions.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                for row in csv.DictReader(stream):
                    self.assertEqual(
                        traces[row["letter"]][int(row["repetition"])],
                        "".join(row[k] for k in columns),
                    )

    def test_followup_claims_against_saved_rows(self):
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")

        def calls(dataset, letters, truth):
            with (ROOT / dataset / "predictions.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                rows = [
                    row
                    for row in csv.DictReader(stream)
                    if row.get("hz", "100") == "100" and row["letter"] in letters
                ]
            self.assertEqual(len(rows), 100 * len(letters))
            self.assertTrue(all(int(row["dot4"]) == truth for row in rows))
            return sum(int(row["raw_dot4"]) for row in rows)

        before = calls("replication", "XY", 1)
        after = calls("matched", "XY", 1)
        alarms = calls("matched", "O", 0)
        self.assertIn(f"{before} of 200</strong> X and Y", page)
        self.assertIn(f"{after} of 200</strong>", page)
        self.assertIn(f"{alarms} false alarms on O", page)
        self.assertIn(f"rose from {before} to {after}", readme)
        self.assertIn(f"False alarms on O reached {alarms}%", readme)
        scores = json.loads(
            (ROOT / "transfer/results.json").read_text(encoding="utf-8")
        )["comparisons"]
        for direction in ("40_to_100", "100_to_40"):
            gap = scores[direction + "_A_direct"]["balanced_gap"]
            self.assertLess(gap, 0)
            self.assertIn(f"<strong>{-100 * gap:.2f} points</strong>", page)
            self.assertIn(f"{-100 * gap:.2f} points", readme)

    def test_figure_and_reported_counts(self):
        svg = comparison(self.data)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (PUBLIC / "comparison.svg").read_text(encoding="utf-8"))
        text = (ROOT / "docs/icub.md").read_text(encoding="utf-8")
        for pair, models in self.data["pairs"].items():
            cells = [", ".join(pair)] + [
                f"{models[k]['xor_correct']:,}" for k in ("A", "G", "AT", "AD")
            ]
            self.assertIn("| " + " | ".join(cells) + " |", text.replace("**", ""))
        with (PUBLIC / "letters.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for name, m in self.data["pairs"]["24"].items():
            invalid = sum(int(row["invalid"]) for row in rows if row["arm"] == name)
            self.assertEqual(invalid, m["invalid"])
            self.assertIn(
                f"| {m['xor_correct']:,} | {m['joint_correct']:,} | {m['and_bal']:.2%} | {invalid} |",
                text,
            )

    def test_local_document_links(self):
        for folder in (ROOT, ROOT / "docs"):
            for doc in folder.glob("*.md"):
                for link in re.findall(
                    r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")
                ):
                    if link.startswith(("https://", "#")):
                        continue
                    self.assertTrue(
                        (doc.parent / link.split("#")[0]).is_file(), (doc, link)
                    )
