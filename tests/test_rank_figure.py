"""Verify the holdout ranking figure against the bundled results."""

from pathlib import Path
import unittest
from xml.etree import ElementTree

from brailleshift.rank_figure import load_runs, render


ROOT = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"


class RankingFigureChecks(unittest.TestCase):
    def test_holdout_counts_and_placements(self):
        runs = load_runs(ROOT)
        self.assertEqual(
            [(hz, count) for hz, count, _ in runs], [(40, 2000), (100, 1000)]
        )
        expected = [("+5.65", "-5.06"), ("+14.10", "-7.74")]
        for (_, _, gaps), labels in zip(runs, expected, strict=True):
            self.assertEqual(tuple(f"{gap:+.2f}" for gap in gaps), labels)

    def test_public_figure_matches_generator(self):
        output = render(ROOT)
        self.assertEqual(
            output.encode("utf-8"), (ROOT / "docs" / "ranking.svg").read_bytes()
        )
        svg = ElementTree.fromstring(output)
        self.assertEqual(svg.attrib["role"], "img")
        self.assertEqual(
            svg.find(f"{SVG}title").attrib["id"], svg.attrib["aria-labelledby"]
        )
        description = svg.find(f"{SVG}desc")
        self.assertEqual(description.attrib["id"], svg.attrib["aria-describedby"])
        labels = [node.text for node in svg.findall(f"{SVG}text")]
        self.assertEqual(labels.count("Ordinary XOR"), 2)
        self.assertEqual(labels.count("Balanced XOR"), 2)
        for label in ("− Direct XOR leads", "+ Dot model leads", "0"):
            self.assertIn(label, labels)
        for label in (
            "40 Hz",
            "2,000 test scans",
            "+5.65",
            "−5.06",
            "100 Hz",
            "1,000 test scans",
            "+14.10",
            "−7.74",
        ):
            self.assertIn(label, labels)
            self.assertIn(label, description.text)
