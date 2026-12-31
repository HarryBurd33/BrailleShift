# How much energy does early stopping use?

**Open question.** The [CPU benchmark](README.md) measured elapsed time.
Neither its timing ratio nor the 18 logical bytes saved predicts joules on a
board. This protocol measures energy drawn from a specified supply rail during
repeated decoding. No board or meter results are included.

## 1. Check the workload on a host

Use the [Bristol setup](../docs/bristol.md#reproduce) and
[non-commercial data terms](../NOTICE.md#bristol). Run from the repository
root with Python 3.12, NumPy and a GCC or Clang host compiler.

```sh
python -m unittest discover -s tests -p test_energy.py -v
python native/embedded.py --data data --out results/board
```

The first command uses synthetic inputs. The second checks the six source
hashes and uses the [CPU runner's four training folds](benchmark.py).
Each preflight compares both decision bits and the logical read count with
Python on every record. The host runs three rounds with two passes per
window. Expect 36 windows, 791 records per pass and these logical byte totals.

| Full | Trained | Adaptive |
|---:|---:|---:|
| 12,659 | 11,606 | 11,588 |

Omit `--out` for a temporary check. The generated `bs_workload.h` contains
recoverable source data. Keep it, compiled objects and firmware private in
an ignored directory. Preserve [attribution](../NOTICE.md) with any reuse.

## 2. Build for the board

Compile [reader.c](reader.c) and [embedded.c](embedded.c) separately with
`BS_STATIC_MODEL`, no link-time optimization, and the generated include path.
For example, this builds two Cortex-M3 objects with Clang.

```sh
for name in reader embedded
do
  clang -target armv7m-none-eabi -mcpu=cortex-m3 -ffreestanding -std=c11 \
    -Os -fno-lto -DBS_STATIC_MODEL -I results/board -fstack-usage \
    -c "native/$name.c" -o "results/board/$name.o"
done
```

Apple Clang 21 produced these **unlinked object sections** with that target
and the Bristol workload. The single model is overwritten on each load.
No heap is required. Use one caller and place the constant arrays in
memory-mapped flash. Check the final linker map and stack on the target.

| Object | Code (`.text`) | Constants (`.rodata`) | Static RAM (`.bss`) |
|---|---:|---:|---:|
| `reader.o` | 1,680 B | 0 B | 7,120 B |
| `embedded.o` | 496 B | 20,001 B | 0 B |

This excludes other sections, stack, runtime, startup and board code. Link
with the board SDK and its compiler runtime. Supply a synchronous GPIO
callback using the board's pin and delay functions. Only [host.c](host.c)
uses host I/O. Leave it out of firmware.

```c
#include "embedded.h"

/* Replace board_* calls with your SDK's functions. */
static void mark(int high) {
    board_write_marker(high);
    if (!high) board_delay_us(1000);  /* leave a visible gap between pulses */
}

int run_test(void) {
    bs_totals t;
    board_init_marker_low();
    return bs_replay(15, 256, mark, &t) &&
           t.records == 791 && t.bytes[BS_FULL] == 12659 &&
           t.bytes[BS_TRAINED] == 11606 && t.bytes[BS_ADAPTIVE] == 11588;
}
```

Save the return status after capture. **Discard the entire run on failure.**
The callback marks a loop over one fold for one policy. Its measured work
includes packet traversal, decoding and a rolling checksum. Model setup,
the checked warm-up pass and comparison of batch checksums occur while low.
The GPIO, loop overhead and other activity on the selected rail can still
affect the result. No sensing, training or transfer from a sensor is timed.

## 3. Capture one complete run

1. Log board revision, measured rail and included peripherals, supply voltage,
   clock and sleep settings, firmware revision, compiler flags, meter range,
   calibration, bandwidth, sampling interval, rounds and passes. Keep them
   fixed across policies. Check for clipping and other power paths.
2. Capture voltage, current and the digital marker on the same timebase.
   Start and finish low. Lengthen batches or increase the sample rate until
   the shortest high pulse has many samples, preferably at least 100.
   Leave several samples low between pulses. Check alignment and repeat
   with longer batches to test sensitivity to edge timing.
3. Each round visits four folds. Within each fold the order is full, trained,
   adaptive in round one. It rotates left once per round. Fifteen rounds
   give 180 pulses. Inspect the trace for glitches. A missed pulse and an
   extra pulse can cancel in the count and mislabel policies.
4. Export a continuous CSV including the low periods. Use this exact header,
   seconds, volts, amperes and a digital 0 or 1. Keep the original trace.

```csv
time_s,voltage_v,current_a,marker
```

## 4. Integrate and compare

Match `--rounds` and `--passes` to firmware. Set the maximum allowed gap
slightly above the expected sample period, accounting for measured jitter.
For example, this command allows 15 microseconds between samples.

```sh
python native/energy.py results/board/capture.csv --rounds 15 --passes 256 \
  --max-gap-s 0.000015 > results/board/energy.json
```

[The analyzer](energy.py) multiplies voltage by current at each timestamp.
It places a marker edge halfway between adjacent samples and integrates
linearly interpolated power by trapezoids over the high intervals. It checks
timestamps, gaps, finite positive voltage, nonnegative current, complete
windows, at least two high samples per window and positive window energy.
Passing these checks alone cannot establish meter accuracy or verify the
pass count.

Within each round, sum the four fold energies for each policy, then divide
by `791 × passes` for joules per record. The JSON includes round totals,
median seconds and joules per record and the median of paired adaptive/trained energy
ratios. A ratio below one favors adaptive for that rail and workload.
Report variation across repeated captures and meter uncertainty before
claiming a difference. The estimate includes idle draw during every pulse.
No baseline is subtracted.
