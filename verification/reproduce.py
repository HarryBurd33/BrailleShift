"""Reproduce the iCub release and verify it against the included results."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brailleshift.records import read_predictions, read_rows  # noqa: E402
from extensions.icub_check import ARCHIVE_SHA256, ARCHIVE_SIZE  # noqa: E402
from extensions import icub_v2  # noqa: E402

URL = "https://zenodo.org/records/7050094/files/reading_braille_data.zip?download=1"
DEFAULT_ARCHIVE = ROOT / "data" / "reading_braille_data.zip"
OUTPUT = ROOT / "results" / "icub"
REFERENCE = ROOT / "icub"
COUNTS = ("n", "xor_correct", "joint_correct")
RATES = ("xor", "joint", "and_bal", "and_accuracy")


def _metrics(path, keys, fields, expected):
    table = {}
    for row in read_rows(path, keys + fields):
        key = tuple(row[name] for name in keys)
        if key in table:
            raise ValueError(f"{path}: duplicate row {key}")
        for name in fields:
            if name in RATES:
                value = float(row[name])
                if not 0 <= value <= 1:
                    raise ValueError(f"{path}: invalid {name} at {key}")
                row[name] = value
            elif not (row[name].isascii() and row[name].isdecimal()):
                raise ValueError(f"{path}: expected integer {name} at {key}")
        table[key] = row
    if len(table) != expected:
        raise ValueError(f"{path}: expected {expected} rows, got {len(table)}")
    return table


def compare_tables(reference: Path, output: Path) -> None:
    """Compare all released CSVs. Only rates permit floating-point roundoff."""
    for filename, keys, fields, expected in (
        (
            "scores.csv",
            ("pair", "arm", "group"),
            (*COUNTS, "xor", "joint", "and_bal", "invalid"),
            120,
        ),
        (
            "letters.csv",
            ("arm", "letter"),
            (*COUNTS, "xor", "joint", "invalid", "and_accuracy"),
            80,
        ),
    ):
        published = _metrics(reference / filename, keys, fields, expected)
        reproduced = _metrics(output / filename, keys, fields, expected)
        if published.keys() != reproduced.keys():
            raise ValueError(f"{filename}: different row identities")
        for key, row in published.items():
            for name in fields:
                a, b = row[name], reproduced[key][name]
                if a == b or (
                    name in RATES and isclose(a, b, abs_tol=1e-12, rel_tol=0)
                ):
                    continue
                raise ValueError(
                    f"{filename}: {key} {name}: released {a}, reproduced {b}"
                )

    summary = json.loads((reference / "results.json").read_text(encoding="utf-8"))
    published = read_predictions(reference / "predictions.csv", summary)
    reproduced = read_predictions(output / "predictions.csv")
    if published != reproduced:
        raise ValueError("Reproduced predictions.csv differs from the release.")


def verify_archive(data: bytes, *, v2=False) -> None:
    size = icub_v2.ARCHIVE_SIZE if v2 else ARCHIVE_SIZE
    digest = icub_v2.ARCHIVE_SHA256 if v2 else ARCHIVE_SHA256
    if len(data) != size or sha256(data).hexdigest() != digest:
        record = "13841759" if v2 else "7050094"
        raise ValueError(
            f"Archive size or SHA-256 does not match Zenodo record {record}."
        )


def get_archive(local: Path | None, *, v2=False) -> Path:
    default = ROOT / "data" / "data_braille_letters_0.0.pkl" if v2 else DEFAULT_ARCHIVE
    archive = local.resolve() if local is not None else default
    size = icub_v2.ARCHIVE_SIZE if v2 else ARCHIVE_SIZE
    if local is not None or archive.exists():
        with archive.open("rb") as source:
            verify_archive(source.read(size + 1), v2=v2)
        return archive

    url = (
        "https://zenodo.org/records/13841759/files/data_braille_letters_0.0.pkl?download=1"
        if v2
        else URL
    )
    print(f"Downloading {size:,} bytes to {archive.relative_to(ROOT)}", flush=True)
    with urlopen(url, timeout=90) as response:
        data = response.read(size + 1)
    verify_archive(data, v2=v2)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as directory:
        temporary = Path(directory) / archive.name
        temporary.write_bytes(data)
        archive.hardlink_to(temporary)
    return archive


def run_python(*args: str | Path) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def check_decoder(archive: Path, name: str, verifier: str):
    released = ROOT / name
    generated = ROOT / "results" / name
    run_python("-m", f"brailleshift.{name}", archive, "--out", generated)
    run_python(
        "verification/compare.py", released / "results.json", generated / "results.json"
    )
    expected = (released / "predictions.csv").read_text(encoding="utf-8")
    if expected != (generated / "predictions.csv").read_text(encoding="utf-8"):
        raise ValueError(f"{name} predictions differ from the release.")
    run_python(
        f"verification/{verifier}.py", archive, "--check", released / "predictions.csv"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing local iCub ZIP")
    parser.add_argument(
        "--with-v2",
        action="store_true",
        help="Also download and reproduce the 100 Hz replication (167 MB)",
    )
    parser.add_argument(
        "--v2-archive",
        type=Path,
        help="Also reproduce the 100 Hz replication from this local file",
    )
    args = parser.parse_args()
    try:
        archive = get_archive(args.archive)
        run_python("verification/audit_icub.py", archive)
        run_python("-m", "brailleshift.icub", archive, "--out", OUTPUT)
        run_python(
            "verification/compare.py",
            REFERENCE / "results.json",
            OUTPUT / "results.json",
        )
        compare_tables(REFERENCE, OUTPUT)
        run_python(
            "verification/independent_icub.py",
            archive,
            "--check",
            REFERENCE / "scores.csv",
        )
        run_python("verification/check_shift.py", archive)

        check_decoder(archive, "decoding", "independent_decoding")
        if args.with_v2 or args.v2_archive is not None:
            source = get_archive(args.v2_archive, v2=True)
            check_decoder(source, "replication", "independent_v2")
            print(
                "PASS: all 12,000 prediction bits on the 1,000 new 100 Hz test scans matched."
            )
            for study in ("matched", "transfer"):
                run_python(
                    "-m",
                    f"brailleshift.{study}",
                    archive,
                    source,
                    "--check",
                    ROOT / study,
                )
            print(
                "PASS: exploratory refits and frozen transfer replayed on both archives."
            )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"iCub reproduction failed: {exc}\n")

    print(
        "PASS: iCub archive, 120 folds, 80 letter summaries and exact decisions "
        "verified in results/icub. Also matched all 166,400 new prediction bits "
        "on 5,200 scans in results/decoding."
    )


if __name__ == "__main__":
    main()
