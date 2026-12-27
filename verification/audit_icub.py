"""Audit static pickle opcodes and 3D letter designs in the pinned iCub ZIP."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickletools import genops
from string import ascii_uppercase
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brailleshift.model import DOTS  # noqa: E402


ARCHIVE_HASH = "e1b3baf315dc25f74cce201da139ca18ddf42991a8f4feb4dc2944c1badf1d5d"
ARCHIVE_SIZE = 25_934_088
MEMBER_HASH = "b77055ea3784b58b2c23336d6ddc0702cbf5c8d8f2b1b995948f67da7eb7ab46"
GROUPS = ("ABCF", "KLMP", "EHDG", "ORNQ")


def check_design(letter, stl):
    """Check the named CAD design. This cannot identify the plate used in a scan."""
    # Binary STL has an 80-byte header, a uint32 count and 50 bytes per triangle.
    count = int.from_bytes(stl[80:84], "little")
    if not count or len(stl) != 84 + 50 * count:
        raise ValueError(f"{letter}: invalid binary STL length")
    triangle = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
    points = np.frombuffer(stl, dtype=triangle, offset=84)["vertices"].reshape(-1, 3)
    # These designs have a flat face at y=5 and apexes at y=6.5. Allow 0.001
    # model units for float32 rounding, below the next mesh ring's 0.0118 gap.
    tol = 0.001
    top = points[:, 1].max()
    if not np.isfinite(points).all() or min(abs(top - 5), abs(top - 6.5)) > tol:
        raise ValueError(f"{letter}: unexpected CAD height or nonfinite vertex")
    peaks = points[points[:, 1] >= 6.5 - tol][:, [0, 2]]
    # A, B and C locate dot 1 and the increasing row and column directions.
    grid = np.array([(x, z) for z in (2, -2) for x in (-4, 0, 4)])
    matches = (np.abs(peaks[:, None] - grid) <= tol).all(axis=2)
    if not matches.any(axis=1).all():
        raise ValueError(f"{letter}: CAD apex outside the six-dot grid")
    actual = "".join(map(str, 1 + np.flatnonzero(matches.any(axis=0))))
    expected = "" if letter == "Space" else DOTS[letter]
    if actual != expected:
        raise ValueError(f"{letter}: CAD dots {actual!r} differ from key {expected!r}")


def audit(path: Path) -> None:
    if not __debug__:
        raise RuntimeError("Run without -O to enable all verification checks.")
    with path.open("rb") as source:
        data = source.read(ARCHIVE_SIZE + 1)
    if len(data) != ARCHIVE_SIZE or sha256(data).hexdigest() != ARCHIVE_HASH:
        raise ValueError("Unexpected iCub ZIP size or SHA-256.")
    with ZipFile(BytesIO(data)) as archive:
        sample = archive.read("data_braille_letters_digits.pkl")
        readme = archive.read("README.md").decode()
        for letter in (*ascii_uppercase, "Space"):
            check_design(letter, archive.read(f"cad_files/braille_letter_{letter}.stl"))
    assert sha256(sample).hexdigest() == MEMBER_HASH, "Unexpected sample member"
    for description in (
        "sampling frequency (in Hz) = 40",
        "number of samples = 51",
        "repetitions per letter = 200",
        "all_samples = data['taxel_data']",
    ):
        assert description in readme, description

    ops = [(op.name, value) for op, value, _ in genops(sample) if op.name != "FRAME"]
    # Resolve only references to literal strings. Never evaluate pickle objects.
    strings = {}
    memo_index = 0
    for i, (name, value) in enumerate(ops):
        if name == "MEMOIZE":
            if ops[i - 1][0] == "SHORT_BINUNICODE":
                strings[memo_index] = ops[i - 1][1]
            memo_index += 1
    decoded = [
        (name, strings.get(value))
        if name in {"BINGET", "LONG_BINGET"}
        else (name, value)
        for name, value in ops
    ]

    buffers = [i for i, (name, _) in enumerate(ops) if name == "BYTEARRAY8"]
    assert [len(ops[i][1]) for i in buffers] == [43_200] + [4_896] * 5_400 + [24]
    rep_index, *trial_indices, _ = buffers
    names_start = decoded.index(("SHORT_BINUNICODE", "braille_letters"))
    # The object block stores all experiment names first, then all letters, then arrays.
    names_and_labels = [
        value
        for name, value in decoded[names_start : trial_indices[0] - 2]
        if name not in {"MEMOIZE", "MARK", "APPENDS"}
    ]
    assert names_and_labels[:5_400] == ["braille_letters"] * 5_400
    labels = names_and_labels[5_400:]
    assert labels == [
        letter for letter in (*ascii_uppercase, "Space") for _ in range(200)
    ]

    repetition_metadata = decoded[rep_index + 1 : names_start]
    assert ("SHORT_BINUNICODE", "i8") in repetition_metadata
    assert ("SHORT_BINUNICODE", "<") in repetition_metadata
    assert ("SHORT_BINUNICODE", "C") in repetition_metadata
    repetitions = np.frombuffer(ops[rep_index][1], dtype="<i8")
    assert repetitions.tolist() == list(range(200)) * 27

    first_trial_metadata = decoded[trial_indices[0] + 1 : trial_indices[1]]
    assert ("SHORT_BINUNICODE", "f8") in first_trial_metadata
    assert ("BINGET", "<") in first_trial_metadata
    trial_shape = [
        ("BININT1", 51),
        ("BININT1", 12),
        ("TUPLE2", None),
        ("MEMOIZE", None),
        ("BINGET", "C"),
    ]
    trial_buffers = []
    for index, next_index in zip(trial_indices, buffers[2:]):
        metadata = decoded[index + 1 : next_index]
        assert any(
            metadata[i : i + len(trial_shape)] == trial_shape
            for i in range(len(metadata))
        )
        trial_buffers.append(ops[index][1])

    all_scans = np.frombuffer(b"".join(trial_buffers), dtype="<f8").reshape(
        5_400, 51, 12
    )
    assert np.isfinite(all_scans).all()
    group_of = {letter: group for group in GROUPS for letter in group}
    selected = [letter for letter in labels if letter in group_of]
    assert Counter(selected) == {letter: 200 for letter in group_of}
    scans = all_scans[np.isin(labels, list(group_of))]
    assert scans.shape == (3_200, 51, 12)
    raw_constant = int((np.ptp(scans, axis=0) == 0).sum())
    sorted_constant = int((np.ptp(np.sort(scans, axis=1), axis=0) == 0).sum())
    assert (raw_constant, sorted_constant) == (0, 131)
    print(
        f"Constant training columns out of 612: raw {raw_constant}, sorted {sorted_constant}."
    )
    # Normalize signed zero so equality means identical sample values.
    scans = np.where(scans == 0, 0.0, scans)
    identical = defaultdict(list)
    for letter, scan in zip(selected, scans):
        identical[scan.tobytes()].append(group_of[letter])
    repeats = [groups for groups in identical.values() if len(groups) > 1]
    duplicate_scans = sum(len(groups) - 1 for groups in repeats)
    cross_fold_sets = sum(len(set(groups)) > 1 for groups in repeats)
    flat = (scans == scans[:, :1, :]).all(axis=1)
    flat_by_taxel = flat.sum(axis=0).tolist()
    flat_scans = int(flat.all(axis=1).sum())
    scans_with_flat = int(flat.any(axis=1).sum())
    assert (duplicate_scans, cross_fold_sets, flat_scans, scans_with_flat) == (
        0,
        0,
        0,
        1621,
    )
    assert flat_by_taxel == [260, 0, 0, 2, 0, 0, 0, 2, 108, 1110, 0, 1091]
    print("Archive: 5,400 finite scans, A-Z and Space, repetitions 0-199 per label")
    print("CAD: all 26 STL dot patterns match the Braille key. Space is blank.")
    print("Layout: little-endian float64, C-order 51 time samples x 12 taxels, 40 Hz")
    print(f"Selected: {len(scans):,} scans, {len(identical):,} unique")
    print(
        f"Duplicate scans beyond the first: {duplicate_scans}; cross-fold duplicate sets: {cross_fold_sets}"
    )
    print(f"Flat scans: {flat_scans}; scans with >=1 flat taxel: {scans_with_flat:,}")
    print(
        f"Flat taxel traces: {flat.sum():,}/{flat.size:,}; by taxel (0-11): {flat_by_taxel}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Local ZIP from Zenodo record 7050094"
    )
    try:
        audit(parser.parse_args().archive)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Archive audit failed: {exc}\n")
