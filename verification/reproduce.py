"""Reproduce the iCub release and verify it against the included results."""

import argparse
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extensions.icub_check import ARCHIVE_SHA256, ARCHIVE_SIZE  # noqa: E402

URL = "https://zenodo.org/records/7050094/files/reading_braille_data.zip?download=1"
DEFAULT_ARCHIVE = ROOT / "data" / "reading_braille_data.zip"
OUTPUT = ROOT / "results" / "icub"
REFERENCE = ROOT / "icub"


def verify_archive(data: bytes) -> None:
    if len(data) != ARCHIVE_SIZE or sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(
            "iCub archive size or SHA-256 does not match Zenodo record 7050094."
        )


def get_archive(local: Path | None) -> Path:
    archive = local.resolve() if local is not None else DEFAULT_ARCHIVE
    if local is not None or archive.exists():
        with archive.open("rb") as source:
            verify_archive(source.read(ARCHIVE_SIZE + 1))
        return archive

    print(f"Downloading the iCub archive to {archive.relative_to(ROOT)}", flush=True)
    with urlopen(URL, timeout=60) as response:
        data = response.read(ARCHIVE_SIZE + 1)
    verify_archive(data)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as directory:
        temporary = Path(directory) / archive.name
        temporary.write_bytes(data)
        archive.hardlink_to(temporary)
    return archive


def run_python(*args: str | Path) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing local iCub ZIP")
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
        run_python(
            "verification/independent_icub.py",
            archive,
            "--check",
            OUTPUT / "scores.csv",
        )
        run_python("verification/check_shift.py", archive)
        reference = (REFERENCE / "predictions.csv").read_text(encoding="utf-8")
        reproduced = (OUTPUT / "predictions.csv").read_text(encoding="utf-8")
        if reproduced != reference:
            raise ValueError("Reproduced predictions.csv differs from the release.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"iCub reproduction failed: {exc}\n")

    print(
        "PASS: iCub archive, aggregate scores and exact decisions verified in results/icub."
    )


if __name__ == "__main__":
    main()
