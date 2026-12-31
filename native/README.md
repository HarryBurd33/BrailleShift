# Does saving 18 bytes make decoding faster?

In this in-memory CPU test, the adaptive reader used 18 fewer logical bytes than the
trained order over 791 records and took **3.85× as long**. Reading all the packed
bytes was fastest. All three readers matched the Python integer decisions and
their respective byte counts on every record.

| Reader | Logical bytes per pass | Median ns per record | Middle 50% |
|---|---:|---:|---:|
| Full packed | 12,659 | 15.41 | 14.86–16.84 |
| Trained order | 11,606 | 54.04 | 51.87–57.24 |
| Adaptive | 11,588 | 224.12 | 192.36–249.01 |

[All 15 timed rounds and build settings](example.json) come from one Apple M3
running macOS 27.2.1 arm64, Apple Clang 21.0.0 at `-O3`, Python 3.12.16 and
NumPy 2.3.5. Divide each `round_ns` time by 256 × 791 for nanoseconds per
record. For the paired ratio, divide adaptive time by trained time within
each round, then take the median. The middle 50% of these ratios was 3.60–4.47.
Two earlier checks on this machine gave medians of 3.73 and 3.82.

These figures measure warm batch throughput on repeated records. Background
load, compiler, cache state and workload can change the result. The test
does not measure single-record latency, acquisition, transfer, physical memory
traffic or energy.

## Measure on an embedded target

The [embedded replay and meter protocol](embedded.md) use one static model,
the same 791 records and a GPIO marker around each batch. The portable C
workload has passed a host replay and a Cortex-M3 compile check. **Board
timing and energy remain unmeasured.**

## Repeat from the repository root

Use Python 3.12, NumPy and a C11 compiler (`cc`, or set `CC` to a Clang or GCC
executable on macOS or Linux). The first command uses synthetic records and
recomputes the summary statistics from the bundled example.
For the second, follow the [Bristol data instructions](../docs/bristol.md#reproduce)
and [reuse terms](../NOTICE.md). The runner checks all six hashes locally, builds
in a temporary directory and prints JSON. If the OS hides the CPU model,
`cpu_model` is null.

```sh
python -m unittest discover -s tests -p test_native.py -v
python native/benchmark.py --data data
```

Python fits the original four folds and learns each order on training rows only.
The unseen width uses round robin. Each policy gets a checked pass, 32 warmup
passes and 15 timed rounds of 256 passes each. The starting policy rotates each
round. A monotonic clock surrounds one call into C per batch. Timing includes
packet framing checks, policy selection, decoding, output writes and a rolling
checksum. The driver checks every final output byte and the all-pass checksum
outside the timer. Separate compilation without link-time optimization keeps
the decoder opaque to the loop. Training, packing and table construction are
outside the timer.

## C contract

[reader.h](reader.h) exposes an immutable model and an allocation-free decoder.
On this build, `sizeof(bs_model)` is **7,120 bytes** per fold. All policies
share a 6,144-byte lookup table within that model. Bounds, gains, biases and
plans account for the other 976 bytes. This excludes allocator overhead,
the stack, packets and the benchmark harness.

Each input buffer must contain the stated length. The reader checks width
`k ≤ 16` and length `1 + 3k`. Correct framing alone cannot detect changed
payloads.

In addition to the [signed score bound](../docs/bounds.md), each head must have
Σ|weight| ≤ 2²³. This bounds the two-head priority by 2 × (2²³)² × 2¹⁵ = 2⁶².
The largest fitted sum was 33,452. The decoder rejects invalid plans and bounds
at model creation. A score of zero always gives class 0.
