"""Check each C decision and read count, then time repeated in-memory batches."""

import argparse
import ctypes as ct
import json
import operator
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))

from brailleshift import data, edge, model  # noqa: E402
from brailleshift.experiment import restrict  # noqa: E402
from brailleshift.schedule import schedules  # noqa: E402

CC = os.environ.get("CC", "cc")
FLAGS = ["-std=c11", "-O3", "-fno-lto", "-Wall", "-Wextra", "-pedantic", "-fPIC"]
FLAGS.append("-dynamiclib" if sys.platform == "darwin" else "-shared")
POLICIES = ("full", "trained", "adaptive")
EXPECTED_BYTES = (12659, 11606, 11588)


class Trial(ct.Structure):
    _fields_ = [
        ("model", ct.c_void_p),
        ("packet", ct.c_char_p),
        ("length", ct.c_size_t),
    ]


def cpu_model():
    """Report only the CPU model. Restricted environments may hide it."""
    try:
        if sys.platform == "darwin":
            return (
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
                or None
            )
        if sys.platform.startswith("linux"):
            with Path("/proc/cpuinfo").open(encoding="utf-8", errors="replace") as info:
                for line in info:
                    key, _, value = line.partition(":")
                    if key.strip().lower() == "model name":
                        return value.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


@contextmanager
def library():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "reader.so"
        subprocess.run(
            [CC, *FLAGS, HERE / "reader.c", HERE / "batch.c", "-o", path], check=True
        )
        lib = ct.CDLL(str(path))
        lib.bs_create.argtypes = [ct.POINTER(ct.c_int64), ct.c_char_p]
        lib.bs_create.restype = ct.c_void_p
        lib.bs_free.argtypes = [ct.c_void_p]
        lib.bs_free.restype = None
        lib.bs_model_bytes.argtypes = []
        lib.bs_model_bytes.restype = ct.c_size_t
        lib.bs_decode.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.c_int]
        lib.bs_decode.restype = ct.c_uint8
        lib.bs_batch.argtypes = [
            ct.POINTER(Trial),
            ct.c_size_t,
            ct.c_int,
            ct.c_size_t,
            ct.POINTER(ct.c_uint8),
        ]
        lib.bs_batch.restype = ct.c_uint64
        yield lib


def model_values(heads, plans):
    if len(heads) != 2 or any(len(h) != 25 for h in heads):
        raise ValueError("Expected two heads of 25 integers")
    values = [operator.index(w) for h in heads for w in h]
    if any(w < -(1 << 63) or w >= 1 << 63 for w in values):
        raise ValueError("Coefficient outside int64")
    slots = bytearray(17 * 48)
    for k in range(17):
        order = plans.get(k, (0, 1, 2) * k)
        if len(order) != 3 * k:
            raise ValueError("Incorrect schedule length")
        slots[48 * k : 48 * k + len(order)] = bytes(operator.index(b) for b in order)
    return values, bytes(slots)


@contextmanager
def prepare(lib, heads, plans):
    values, slots = model_values(heads, plans)
    ptr = lib.bs_create((ct.c_int64 * 50)(*values), slots)
    if not ptr:
        raise ValueError("Invalid native model, schedule or allocation failure")
    try:
        yield ptr
    finally:
        lib.bs_free(ptr)


def reference(row, heads, plans):
    packet = edge.pack(row)
    answers = edge.dense(heads, row)
    expected = [(len(packet) << 2) | (answers[1] << 1) | answers[0]]
    for policy, plan in (("fixed", plans.get(packet[0])), ("adaptive", None)):
        pred, used, _ = edge.infer(edge.reader(packet), heads, policy, schedule=plan)
        if pred != answers:
            raise RuntimeError("Python prefix and dense decisions disagree")
        expected.append((used << 2) | (pred[1] << 1) | pred[0])
    return packet, expected


def bristol_folds(folder):
    """Share the exact training folds and checked Python answers between targets."""
    views, *_ = data.load(folder)
    labels, x = restrict(views["response"])
    counts = x.astype(np.int64)
    if not np.array_equal(x, counts):
        raise ValueError("Replay requires integer counts")
    y = model.gates(model.bits(labels))
    folds = []
    for _, train, test in model.splits(labels, model.PRIMARY):
        heads = edge.quantize(model.fit(x[train], labels[train], y[train]))
        plans, _ = schedules(x[train], heads)
        records = [reference(row, heads, plans) for row in counts[test]]
        folds.append((heads, plans, records))
    answers = [codes for _, _, records in folds for _, codes in records]
    totals = tuple(sum(code >> 2 for code in col) for col in zip(*answers))
    if len(folds) != 4 or len(answers) != 791 or totals != EXPECTED_BYTES:
        raise RuntimeError(
            f"Unexpected Bristol replay: {len(answers)} trials, {totals} bytes"
        )
    return folds


def bristol(lib, stack, folder):
    rows, answers = [], []
    for heads, plans, records in bristol_folds(folder):
        ptr = stack.enter_context(prepare(lib, heads, plans))
        for packet, codes in records:
            rows.append(Trial(ptr, packet, len(packet)))
            answers.append(codes)
    expected = [bytes(col) for col in zip(*answers)]
    return (Trial * len(rows))(*rows), expected


def measure(lib, rows, mode, expected, passes):
    """One timed foreign call. Check final pass byte for byte and all-pass checksum."""
    out = (ct.c_uint8 * len(rows))()
    start = perf_counter_ns()
    actual = lib.bs_batch(rows, len(rows), mode, passes, out)
    elapsed = perf_counter_ns() - start
    checksum = 0
    for i, code in enumerate(expected):
        if out[i] != code:
            raise RuntimeError(f"{POLICIES[mode]} disagrees at trial {i}")
        checksum = (257 * checksum + code) % (1 << 64)
    if actual != (passes * checksum) % (1 << 64):
        raise RuntimeError(f"{POLICIES[mode]} checksum mismatch")
    return elapsed, actual


def quartiles(values):
    return dict(
        zip(("q1", "median", "q3"), np.percentile(values, [25, 50, 75]).tolist())
    )


def benchmark(lib, rows, expected, rounds=15, passes=256):
    warmup = max(1, passes // 8)
    elapsed = np.empty((rounds, 3), dtype=np.int64)
    checksums = [0] * 3
    for mode in range(3):
        measure(lib, rows, mode, expected[mode], 1)
        measure(lib, rows, mode, expected[mode], warmup)
    for turn in range(rounds):
        for offset in range(3):
            mode = (turn + offset) % 3
            elapsed[turn, mode], checksums[mode] = measure(
                lib, rows, mode, expected[mode], passes
            )
    samples = elapsed / (passes * len(rows))
    return {
        "model_bytes": lib.bs_model_bytes(),
        "records": len(rows),
        "rounds": rounds,
        "passes_per_round": passes,
        "warmup_passes": warmup,
        "logical_bytes_per_pass": {
            name: sum(code >> 2 for code in col)
            for name, col in zip(POLICIES, expected)
        },
        "batch_checksums": dict(zip(POLICIES, map(hex, checksums))),
        "round_ns": [dict(zip(POLICIES, times)) for times in elapsed.tolist()],
        "ns_per_record": {
            name: quartiles(samples[:, i]) for i, name in enumerate(POLICIES)
        },
        "adaptive_over_trained_time": quartiles(elapsed[:, 2] / elapsed[:, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        version = subprocess.check_output([CC, "--version"], text=True).splitlines()[0]
        with library() as lib, ExitStack() as stack:
            rows, expected = bristol(lib, stack, args.data)
            report = benchmark(lib, rows, expected)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(
                platform=platform.platform(),
                cpu_model=cpu_model(),
                compiler=version,
                flags=FLAGS,
                python=platform.python_version(),
                numpy=np.__version__,
                **report,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
