"""Compose the validated offline studies into a single GitHub Pages entry point."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

from .decoding import check_plan
from .records import read_predictions
from . import replication
from .scorecard import check_scan_audit, load_rows, scorecard

ROOT = Path(__file__).resolve().parents[1]
ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
<rect width="32" height="32" rx="7" fill="#10363c"/>
<g stroke-width="6" stroke-linecap="round">
<path stroke="#b8eed4" d="M11 8h.1M11 16h.1M11 24h.1"/>
<path stroke="#f4885d" d="M21 8h.1M21 16h.1"/>
</g></svg>"""


def timing_study(folder):
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    rows = read_predictions(folder / "predictions.csv", data)
    # Use the same individual scans for both sides of each comparison.
    paired = {}
    for ref in ("A", "G", "AT"):
        paired[ref] = {}
        for letter in data["plan"]["letters"]:
            subset = [r for r in rows if r["letter"] == letter]

            def correct(r, key):
                return r[key + "_xor"] == r["xor_target"]

            a = sum(correct(r, "AD") for r in subset)
            b = sum(correct(r, ref) for r in subset)
            gain = sum(correct(r, "AD") and not correct(r, ref) for r in subset)
            paired[ref][letter] = [a, b, gain, gain + b - a]
    data["paired"] = paired
    return data


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in decoder results.json.")
    return fields


def decoder_study(folder, *, repeat=False):
    if repeat:
        replication.check_plan()
    else:
        check_plan()
    data = json.loads(
        (folder / "results.json").read_text(encoding="utf-8"),
        object_pairs_hook=_unique_fields,
    )
    check_scan_audit(
        data.get("audit") if isinstance(data, dict) else None,
        repetitions=100 if repeat else 200,
    )
    rows = load_rows(folder / "predictions.csv", replication=repeat)
    compute = replication.scorecard if repeat else scorecard
    expected = compute(rows, {"duplicate_rows": 0, "shared_traces": 0})
    # Python equality treats False as zero and True as one. Keep JSON types.
    if json.dumps(expected, sort_keys=True, allow_nan=False) != json.dumps(
        data, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Decoding predictions disagree with results.json.")
    # Each four-character string holds a direct decision and two estimated dots.
    columns = ["raw_direct_xor", "raw_direct_and", "raw_dot2", "raw_dot4"]
    traces = {}
    for row in rows:
        sample = "".join(str(row[k]) for k in columns)
        traces.setdefault(row["letter"], []).append(sample)
    return {**data, "trace_columns": columns, "traces": traces}


def insert(text, marker, replacement):
    """Fail on stale templates rather than silently dropping a section."""
    if text.count(marker) != 1:
        raise ValueError(f"Expected one template marker {marker!r}.")
    return text.replace(marker, replacement, 1)


def section(name, data):
    template = Path(__file__).with_name(name + ".html").read_text(encoding="utf-8")
    styles, body, script = template.split("<!-- PART -->")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return styles, body, insert(script, f"__{name.upper()}__", payload)


def cpu_sample():
    """Report a paired timing ratio, not the ratio of two median times."""
    sample = json.loads((ROOT / "native/example.json").read_text(encoding="utf-8"))
    ratio = sample["adaptive_over_trained_time"]["median"]
    logical = sample["logical_bytes_per_pass"]
    saved = logical["trained"] - logical["adaptive"]
    return (
        '<div class="panel space"><h3>Did fewer reads save CPU time?</h3>'
        f"<p>Across {sample['records']} records, adaptive ordering saved {saved} logical bytes "
        f"over the trained fixed order. It took <strong>{ratio:.2f}× as long</strong> "
        "in one warm, in-memory Apple M3 benchmark. Reading the full packet was fastest.</p>"
        f'<p class="tiny">The ratio is the median of {sample["rounds"]} paired rounds using a C11 reader. '
        "This measures batch throughput on one CPU. It excludes acquisition and data transfer. "
        '<a href="https://github.com/HarryBurd33/BrailleShift/tree/main/native">C code and timings ↗</a> · '
        '<a href="https://github.com/HarryBurd33/BrailleShift/blob/main/native/embedded.md">Board and meter protocol ↗</a></p></div>'
    )


def build(pilot, icub, decoding=ROOT / "decoding", repeat=ROOT / "replication"):
    """Embed derived results and discrete decisions. No recordings or requests."""
    page = (pilot / "index.html").read_text(encoding="utf-8")
    styles, bodies, scripts = (
        "".join(blocks)
        for blocks in zip(
            section(
                "decoding",
                dict(
                    original=decoder_study(decoding),
                    replication=decoder_study(repeat, repeat=True),
                ),
            ),
            section("icub", timing_study(icub)),
            strict=True,
        )
    )
    replacements = (
        ("<!-- CPU measurement -->", cpu_sample()),
        (
            "</head>",
            '<meta name="description" content="Compare two decoders across 7,800 tactile scans. Explore failures on unseen Braille letters, organoid recordings and a byte-by-byte replay.">\n'
            f'<link rel="icon" href="data:image/svg+xml,{quote(ICON)}">\n</head>',
        ),
        ("</style>", styles + "</style>"),
        ('class="skip-link" href="#scores"', 'class="skip-link" href="#decoding"'),
        (
            '<a href="#scores">Results</a>',
            '<a href="#inspect">Scans</a><a href="#icub">iCub</a><a href="#bristol">Organoids</a>',
        ),
        (
            '<a href="#replay">Byte replay</a>',
            '<a href="#replay">Byte replay</a><a href="https://github.com/HarryBurd33/BrailleShift">GitHub ↗</a>',
        ),
        (
            "<h1>Does the rule survive an unfamiliar letter?</h1>",
            "<h2>Does the rule survive an unfamiliar letter?</h2>",
        ),
        (
            "Offline experiment &nbsp; / &nbsp; 16 letters",
            "Bristol pilot &nbsp; / &nbsp; 16 letters",
        ),
        (
            '<main>\n<section class="hero">',
            "<main>" + bodies + '<section id="bristol" class="hero">',
        ),
        ("</body>", scripts + "</body>"),
    )
    for marker, replacement in replacements:
        page = insert(page, marker, replacement)
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8").strip()
    return (
        page
        + "\n<!-- Original software only. The data and reports retain their own terms.\n"
        + license_text
        + "\n-->\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=Path("example"))
    p.add_argument("--icub", type=Path, default=Path("icub"))
    p.add_argument("--decoding", type=Path, default=Path("decoding"))
    p.add_argument("--replication", type=Path, default=Path("replication"))
    p.add_argument("--out", type=Path, default=Path("docs/index.html"))
    args = p.parse_args()
    try:
        page = build(args.pilot, args.icub, args.decoding, args.replication)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.exit(1, f"Dashboard build failed: {exc}\n")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
