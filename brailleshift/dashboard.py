"""Build the two-study offline report and optional GitHub Pages entry point."""

import argparse
import csv
import json
from pathlib import Path


def build(pilot, icub):
    """Embed only derived results in a portable HTML file."""
    page = (pilot / "index.html").read_text(encoding="utf-8")
    data = json.loads((icub / "results.json").read_text(encoding="utf-8"))
    with (icub / "predictions.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # Aggregate paired changes before sharing the interactive summary.
    paired = {}
    for ref in ("A", "G", "AT"):
        paired[ref] = {}
        for letter in data["plan"]["letters"]:
            subset = [r for r in rows if r["letter"] == letter]
            if len(subset) != data["plan"]["per_letter"]:
                raise ValueError("Unexpected repetition count")

            def correct(r, key):
                return r[key + "_xor"] == r["xor_target"]

            a = sum(correct(r, "AD") for r in subset)
            b = sum(correct(r, ref) for r in subset)
            gain = sum(correct(r, "AD") and not correct(r, ref) for r in subset)
            paired[ref][letter] = [a, b, gain, gain + b - a]
    data["paired"] = paired
    template = Path(__file__).with_name("icub.html").read_text(encoding="utf-8")
    sheet, front, script = template.split("<!-- PART -->")
    page = page.replace("</style>", sheet + "</style>", 1)
    page = page.replace(
        '<a href="#scores">Results</a>',
        '<a href="#icub">iCub</a><a href="#bristol">Organoids</a>',
        1,
    )
    page = page.replace("<main>", "<main>" + front + '<div id="bristol"></div>', 1)
    page = page.replace(
        "<h1>Does the rule survive an unfamiliar letter?</h1>",
        "<h2>Does the rule survive an unfamiliar letter?</h2>",
    )
    page = page.replace(
        "Offline experiment &nbsp; / &nbsp; 16 letters",
        "Bristol pilot &nbsp; / &nbsp; 16 letters",
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return page.replace("</body>", script.replace("__ICUB__", payload) + "</body>", 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=Path("example"))
    p.add_argument("--icub", type=Path, default=Path("icub"))
    p.add_argument("--out", type=Path, default=Path("docs/index.html"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(args.pilot, args.icub), encoding="utf-8")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
