"""Load the six published tables using explicit columns and verified byte hashes.

The trigger key is internal to the neural files. No primary analysis pairs a neural row
with an input trial. A secondary restriction checks a proposed key convention. The delivered input and the response are separate views.
"""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase
from urllib.request import urlopen

import numpy as np

BASE = "https://data.bris.ac.uk/datasets/19qmlywobvl3u22pzo67z3bc6l/"
MANIFEST = {
    "derived/three_organoid_24_channel_spike_counts.csv": "4f8360a98d9fa58b588ca4e777ed7fc77b93e49d42a0c5afcf9bd49f56cef7c2",
    "encoded_tactile_inputs/encoded_tactile_stimulation_parameters.csv": "9c6b1013cea3e87ef9c00eca0f55bcbe3864cf84551ffb17e4b71e3eb04dda54",
    "single_organoid_3239/single_organoid_channel_spike_counts.csv": "4276c558d11732d35daa495c227a6810e763ba58a212a41b0627bc8635a98dbe",
    "three_organoids_4063/organoid_1_channels_40_47_spike_counts.csv": "c24b6174918e8047b7ca0934fd941d2fa43948bd315aa9f253072ab6e782b3af",
    "three_organoids_4063/organoid_2_channels_48_55_spike_counts.csv": "281ba8a61973b657f80dc17ed33411a5807a610209d60b64aac500b43ee30d9e",
    "three_organoids_4063/organoid_3_channels_56_63_spike_counts.csv": "d98aeaef7fbec045caf262c8c44fe0033f7e72203c9fbcf2926e4dce2e65011c",
}
PARAMS = (
    "number_of_pulses",
    "phase_duration_us",
    "phase_amplitude_uA",
    "trigger_delay_us",
)
CUBE = "ABCDEFGHKLMNOPQR"
NOTICE = (
    "Contains information licensed under the Non-Commercial Government Licence v2.0. "
    "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/ "
    "Ward-Cherrier, Liu & Philamore (2026), University of Bristol. "
    "https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l"
)


def verify(payload, key):
    if sha256(payload).hexdigest() != MANIFEST[key]:
        raise ValueError(
            f"SHA-256 mismatch for {key}. Check the source version before proceeding."
        )


def local_path(folder, key):
    # Accept either the downloader's flat directory or the publisher's subfolders.
    folder = Path(folder)
    return folder / key if (folder / key).is_file() else folder / Path(key).name


def fetch(folder):
    print(NOTICE)
    Path(folder).mkdir(parents=True, exist_ok=True)
    for key in MANIFEST:
        path = local_path(folder, key)
        if path.exists():
            verify(path.read_bytes(), key)
        else:
            with urlopen(BASE + key, timeout=60) as response:
                payload = response.read(2_000_000)
            verify(payload, key)
            with path.open("xb") as f:
                f.write(payload)
        print("verified", path.name)


def table(folder, key):
    path = local_path(folder, key)
    verify(path.read_bytes(), key)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            letter = row["braille_letter"]
            if ascii_uppercase.index(letter) != int(row["braille_letter_index"]):
                raise ValueError("Inconsistent label")
            yield row


def counts(rows, first, n):
    out = {}
    for row in rows:
        key = row["braille_letter"], int(row["trigger"])
        if key in out:
            raise ValueError(f"Duplicate neural key {key}")
        out[key] = tuple(
            int(row[f"channel_{i}_spike_count"]) for i in range(first, first + n)
        )
    return out


def audit_merged(merged, parts):
    """Check every delivered block against its own source file."""
    if set(merged) != set.union(*(set(p) for p in parts)):
        raise ValueError("Merged key coverage differs from source union")
    retained, exclusions = {}, []
    for key, row in sorted(merged.items()):
        missing = []
        for i, source in enumerate(parts):
            block = row[8 * i : 8 * i + 8]
            if key not in source:
                if any(block):
                    raise ValueError(f"Nonzero block without matching source at {key}")
                missing.append(i + 1)
            elif block != source[key]:
                raise ValueError(f"Mismatched block {i + 1} at {key}")
        if missing:
            exclusions.append(
                dict(letter=key[0], trigger=key[1], absent_blocks=missing)
            )
        else:
            retained[key] = row
    return retained, exclusions


def regions(rows):
    out = defaultdict(dict)
    for row in rows:
        key = row["braille_letter"], int(row["trial_index"])
        channel = int(row["stimulation_region_index"])
        if channel in out[key]:
            raise ValueError(f"Duplicate input region {key}, {channel}")
        out[key][channel] = tuple(float(row[p] or "nan") for p in PARAMS)
    for key, sample in sorted(out.items()):
        if set(sample) != set(range(8)):
            raise ValueError(f"Expected 8 regions for {key}")
        yield key, [sample[i] for i in range(8)]


def audit_trigger_timing(delays_us):
    """Compare stored fields with the 10 ms exclusion in Liu et al. §2.3.1.

    This descriptive comparison does not assume that electrical delivery and
    the stored delay field use the same clock. It uses every input trial.
    """
    delays = np.asarray(delays_us, dtype=float)
    if delays.ndim != 2 or delays.shape[1] != 8 or not len(delays):
        raise ValueError("Expected a nonempty trial-by-eight delay matrix")
    if not np.isfinite(delays).all():
        raise ValueError("Timing probe requires complete delay fields")
    cutoff_us = 10_000
    after = delays > cutoff_us
    spans = np.ptp(delays, axis=1)
    return dict(
        cutoff_us=cutoff_us,
        fields=int(delays.size),
        trials=len(delays),
        fields_after_cutoff=int(after.sum()),
        trials_any_after_cutoff=int(after.any(axis=1).sum()),
        trials_all_after_cutoff=int(after.all(axis=1).sum()),
        span_min_us=float(spans.min()),
        span_median_us=float(np.median(spans)),
        span_max_us=float(spans.max()),
    )


def audit_input_coverage(rows, keys, valid):
    """Count trials once per depth. Position metadata never enters a model."""
    metadata = {}
    for row in rows:
        key = row["braille_letter"], int(row["trial_index"])
        values = float(row["indentation_depth_mm"]), float(row["robot_x_mm"])
        if not np.isfinite(values).all() or (
            key in metadata and metadata[key] != values
        ):
            raise ValueError(f"Invalid or inconsistent input metadata for {key}")
        metadata[key] = values
    by_depth = {}
    for key, complete in zip(keys, valid, strict=True):
        depth, _ = metadata[key]
        group = by_depth.setdefault(
            depth,
            dict(
                depth_mm=depth, trials=0, incomplete=0, cube_trials=0, cube_incomplete=0
            ),
        )
        group["trials"] += 1
        group["incomplete"] += int(not complete)
        if key[0] in CUBE:
            group["cube_trials"] += 1
            group["cube_incomplete"] += int(not complete)
    return dict(
        robot_x_mm_values=sorted({x for _, x in metadata.values()}),
        by_depth=[by_depth[depth] for depth in sorted(by_depth)],
    )


def load(folder):
    merged, encoded, single, *blocks = list(MANIFEST)
    records = counts(table(folder, merged), 40, 24)
    parts = [counts(table(folder, k), 40 + 8 * i, 8) for i, k in enumerate(blocks)]
    kept, exclusions = audit_merged(records, parts)
    extra = counts(table(folder, single), 32, 8)
    encoded_rows = list(table(folder, encoded))
    keys, samples = zip(*regions(encoded_rows))
    E = np.asarray(samples, float)
    labels = np.array([k[0] for k in keys])
    valid = np.isfinite(E).all(axis=(1, 2))
    trigger_timing = audit_trigger_timing(E[:, :, 3])
    input_coverage = audit_input_coverage(encoded_rows, keys, valid)

    def matrix(index):
        return np.array([k[0] for k in sorted(index)]), np.array(
            [index[k] for k in sorted(index)], float
        )

    response, separate = matrix(kept), matrix(extra)
    inputs = labels[valid], E[valid]
    views = {"input": inputs, "response": response, "single": separate}
    audit = dict(
        attribution=NOTICE,
        sha256=MANIFEST,
        raw_input_samples=len(E),
        raw_merged_rows=len(records),
        excluded_responses=exclusions,
        missing_fields={
            p: int(np.isnan(E[:, :, j]).sum()) for j, p in enumerate(PARAMS)
        },
        incomplete_inputs=int((~valid).sum()),
        delay_range_us=[float(E[:, :, 3].min()), float(E[:, :, 3].max())],
        above_article_delay_range=int((E[:, :, 3] > 4000).sum()),
        trigger_timing=trigger_timing,
        input_coverage=input_coverage,
        complete_by_letter={
            k: dict(sorted(Counter(letters.tolist()).items()))
            for k, (letters, _) in views.items()
        },
        complete_cube={
            k: int(np.isin(letters, list(CUBE)).sum())
            for k, (letters, _) in views.items()
        },
    )
    # Mills (2026) proposed a possible key convention. Use its intersection
    # for a separate sensitivity run only. The result is still scored by letter.
    candidate_inputs = {
        (letter, trial + 1): sample
        for (letter, trial), sample, ok in zip(keys, E, valid)
        if ok
    }
    common = sorted(set(candidate_inputs) & set(kept) & set(extra))
    assumed = {
        name: matrix({k: series[k] for k in common})
        for name, series in [
            ("input", candidate_inputs),
            ("response", kept),
            ("single", extra),
        ]
    }
    audit["candidate_intersection"] = len(common)
    audit["candidate_cube"] = sum(k[0] in CUBE for k in common)
    timing = labels, E[:, :, 3].mean(1, keepdims=True)
    return views, timing, audit, assumed
