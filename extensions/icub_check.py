"""Validate and optionally export the sample-based iCub tactile Braille data.

The pinned Zenodo archive stores the data in a pickle. This tool inspects its
opcodes as bytes and copies the numeric buffers without executing the pickle.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickletools import genops
from string import ascii_uppercase
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

NOTICE = (
    "Simon F. Müller-Cleve and Istituto Italiano di Tecnologia (IIT), 2022. "
    "Tactile Braille Letters Dataset. CC BY 4.0. https://doi.org/10.5281/zenodo.7050094"
)
ARCHIVE_SIZE = 25_934_088
ARCHIVE_SHA256 = "e1b3baf315dc25f74cce201da139ca18ddf42991a8f4feb4dc2944c1badf1d5d"
MEMBER = "data_braille_letters_digits.pkl"
MEMBER_SHA256 = "b77055ea3784b58b2c23336d6ddc0702cbf5c8d8f2b1b995948f67da7eb7ab46"
LETTERS = (*ascii_uppercase, "Space")
REPETITIONS_PER_LABEL = 200
TRIAL_SHAPE = (51, 12)
TRIAL_COUNT = len(LETTERS) * REPETITIONS_PER_LABEL


def load_icub(archive_path: Path) -> dict[str, np.ndarray]:
    """Return X (trial, time sample, taxel), labels, and repetitions."""
    with archive_path.open("rb") as source:
        archive_bytes = source.read(ARCHIVE_SIZE + 1)
    if sha256(archive_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(
            "ZIP SHA-256 mismatch. Expected the archive from Zenodo record 7050094."
        )

    with ZipFile(BytesIO(archive_bytes)) as archive:
        member_bytes = archive.read(MEMBER)
    if sha256(member_bytes).hexdigest() != MEMBER_SHA256:
        raise ValueError(f"SHA-256 mismatch for {MEMBER}.")

    buffers = [
        value
        for opcode, value, _ in genops(member_bytes)
        if opcode.name == "BYTEARRAY8"
    ]
    if [len(buffer) for buffer in buffers] != [43200] + [4896] * TRIAL_COUNT + [24]:
        raise ValueError("Unexpected iCub buffer layout.")

    # Static inspection of the verified member established the label order,
    # little-endian dtypes, and C-order (51, 12) trial layout.
    repetitions = np.frombuffer(buffers[0], dtype="<i8").copy()
    expected = np.tile(np.arange(REPETITIONS_PER_LABEL), len(LETTERS))
    if not np.array_equal(repetitions, expected):
        raise ValueError("Unexpected iCub repetition order.")

    labels = np.repeat(np.array(LETTERS, dtype="<U5"), REPETITIONS_PER_LABEL)
    X = np.empty((TRIAL_COUNT, *TRIAL_SHAPE), dtype="<f8")
    for trial, buffer in zip(X, buffers[1:-1]):
        trial[:] = np.frombuffer(buffer, dtype="<f8").reshape(TRIAL_SHAPE, order="C")
    if not np.isfinite(X).all():
        raise ValueError("The iCub samples contain a non-finite value.")

    return {"X": X, "labels": labels, "repetitions": repetitions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Local ZIP from Zenodo record 7050094"
    )
    parser.add_argument(
        "--out", type=Path, help="Write a new .npz with X, labels, and repetitions"
    )
    args = parser.parse_args()
    try:
        arrays = load_icub(args.archive)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            # Publish the completed NPZ atomically. The link fails if the output exists.
            with TemporaryDirectory(dir=args.out.parent) as temp_dir:
                temporary = Path(temp_dir) / "icub.npz"
                np.savez_compressed(temporary, **arrays)
                args.out.hardlink_to(temporary)
    except (BadZipFile, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(NOTICE)
    print(f"Verified ZIP and {MEMBER} SHA-256 hashes.")
    print(
        f"X shape {arrays['X'].shape}. A–Z and Space, 200 trials per label. All samples finite."
    )
    if args.out is not None:
        print(f"Wrote {args.out} with keys X, labels, and repetitions.")


if __name__ == "__main__":
    main()
