"""Cross-check the published study tables against the public result files."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def table_row(*values):
    return "| " + " | ".join(map(str, values)) + " |"


class PublicClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial = json.loads(read("decoding/results.json"))
        cls.second = json.loads(read("replication/results.json"))
        cls.first_text = read("docs/decoding.md")
        cls.second_text = read("docs/replication.md")

    def test_headline_rows_and_prespecified_tables(self):
        for hz, result, document in [
            (40, self.initial, self.first_text),
            (100, self.second, self.second_text),
        ]:
            models = result["holdout"]["models"]
            direct, dots = models["raw_direct"], models["raw_dots"]
            self.assertIn(
                table_row(
                    f"[{hz} Hz · {direct['n']:,} test scans]({'decoding' if hz == 40 else 'replication'}/predictions.csv)",
                    f"{direct['xor_correct']:,} → {dots['xor_correct']:,}",
                    f"{direct['balanced_xor']:.2%} → {dots['balanced_xor']:.2%}",
                    f"{direct['joint']:.2%} → {dots['joint']:.2%}",
                ),
                read("README.md"),
            )
            for key, m in models.items():
                view, method = key.split("_")
                if hz == 40:
                    dev = self.initial["cube"]["models"][key]
                    label = view if view in ("A", "AD") else view.capitalize()
                    self.assertIn(
                        table_row(
                            f"{label} {method}",
                            f"{dev['xor']:.2%}",
                            f"{dev['joint']:.2%}",
                            f"{m['xor']:.2%}",
                            f"{m['balanced_xor']:.2%}",
                            f"{m['joint']:.2%}",
                        ),
                        document,
                    )
                    if key not in ("raw_dots", "raw_direct"):
                        continue
                label = "Raw" if view == "raw" else "Amount"
                if hz == 40:
                    label = "Dot model" if method == "dots" else "Direct"
                else:
                    label += " " + method
                self.assertIn(
                    table_row(
                        label,
                        f"{m['tp']} / {m['positives']:,}",
                        f"{m['tn']} / {m['negatives']:,}",
                        f"{m['xor']:.2%}",
                        f"{m['balanced_xor']:.2%}",
                        f"{m['joint']:.2%}",
                        m["invalid"],
                    ),
                    document,
                )

    def test_letter_failures_and_exploratory_crossovers(self):
        first, second = (
            self.initial["holdout"]["letters"],
            self.second["holdout"]["letters"],
        )
        for c, item in first.items():
            states = "".join(str(x) for x in item["target"][:2])
            hits = [
                study[c]["xor_correct"][arm]
                for study in (first, second)
                for arm in ("raw_direct", "raw_dots")
            ]
            self.assertIn(table_row(c, states, *hits), self.second_text)
        for result in (self.initial, self.second):
            a, b = result["exploratory"]["positive_share_at_tie"]
            self.assertIn(f"{a / b:.2%}", read("docs/index.html"))

    def test_native_claim_from_saved_measurements(self):
        ratio = json.loads(read("native/example.json"))["adaptive_over_trained_time"][
            "median"
        ]
        for doc in ("README.md", "native/README.md", "docs/index.html"):
            self.assertIn(f"{ratio:.2f}×", read(doc))
