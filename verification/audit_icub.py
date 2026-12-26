"""Audit the pinned iCub sample archive using only static pickle opcodes."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickletools import genops
from string import ascii_uppercase
from zipfile import ZipFile

import numpy as np


ARCHIVE_HASH = "e1b3baf315dc25f74cce201da139ca18ddf42991a8f4feb4dc2944c1badf1d5d"
MEMBER_HASH = "b77055ea3784b58b2c23336d6ddc0702cbf5c8d8f2b1b995948f67da7eb7ab46"
GROUPS = ("ABCF", "KLMP", "EHDG", "ORNQ")


def audit(path: Path) -> None:
    data = path.read_bytes()
    assert sha256(data).hexdigest() == ARCHIVE_HASH, "Unexpected iCub ZIP"
    with ZipFile(BytesIO(data)) as archive:
        sample = archive.read("data_braille_letters_digits.pkl")
        readme = archive.read("README.md").decode()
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
    print("Archive: 5,400 finite scans, A–Z and Space, repetitions 0–199 per label")
    print("Layout: little-endian float64, C-order 51 time samples × 12 taxels, 40 Hz")
    print(f"Selected: {len(scans):,} scans, {len(identical):,} unique")
    print(
        f"Duplicate scans beyond the first: {duplicate_scans}; cross-fold duplicate sets: {cross_fold_sets}"
    )
    print(f"Flat scans: {flat_scans}; scans with ≥1 flat taxel: {scans_with_flat:,}")
    print(
        f"Flat taxel traces: {flat.sum():,}/{flat.size:,}; by taxel (0–11): {flat_by_taxel}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all verification checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Local ZIP from Zenodo record 7050094"
    )
    audit(parser.parse_args().archive)
