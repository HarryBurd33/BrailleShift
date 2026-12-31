"""Generate the local C workload and check the board entry point on this host."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brailleshift.data import NOTICE  # noqa: E402
from native import benchmark as bench  # noqa: E402


def header(folds):
    lines = [f"/* {NOTICE} Keep local. */"]
    entries = []
    for i, (heads, plans, records) in enumerate(folds):
        weights, slots = bench.model_values(heads, plans)
        packets = b"".join(packet for packet, _ in records)
        answers = b"".join(bytes(codes) for _, codes in records)
        for kind, name, values in (
            ("int64_t", "heads", weights),
            ("uint8_t", "plans", slots),
            ("uint8_t", "packets", packets),
            ("uint8_t", "answers", answers),
        ):
            lines.append(f"static const {kind} {name}{i}[] = {{")
            for j in range(0, len(values), 16):
                lines.append("    " + ", ".join(map(str, values[j : j + 16])) + ",")
            lines.append("};")
        entries.append(
            f"    {{heads{i}, plans{i}, packets{i}, answers{i}, "
            f"{len(records)}, sizeof packets{i}}},"
        )
    return "\n".join([*lines, "static const fold folds[] = {", *entries, "};", ""])


def host_check(source):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "bs_workload.h").write_text(source, encoding="utf-8")
        exe = path / "replay"
        subprocess.run(
            [
                bench.CC,
                "-std=c11",
                "-O3",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-fno-lto",
                "-DBS_STATIC_MODEL",
                "-I",
                tmp,
                bench.HERE / "reader.c",
                bench.HERE / "embedded.c",
                bench.HERE / "host.c",
                "-o",
                exe,
            ],
            check=True,
        )
        return tuple(map(int, subprocess.check_output([exe], text=True).split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--out", type=Path, help="Keep bs_workload.h in this private build directory"
    )
    args = parser.parse_args()
    try:
        source = header(bench.bristol_folds(args.data))
        result = host_check(source)
        if result != (791, *bench.EXPECTED_BYTES, 36):
            raise RuntimeError(f"Unexpected host replay totals {result}")
        print(f"Host verified {result[0]} records, {result[4]} marker windows")
        for policy, count in zip(bench.POLICIES, result[1:4], strict=True):
            print(f"{policy} logical bytes per pass = {count}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / "bs_workload.h"
            path.write_text(source, encoding="utf-8")
            print(f"Local data-derived header written to {path}")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
