# Bristol pilot

![Familiar and unseen letter performance](../example/comparison.svg)

## A two-dot experiment

Dots 2 and 4 are the two input bits. The sum is 1 when exactly one is raised (XOR). The carry is 1 when both are raised (AND). The other dots define four backgrounds.

| Fixed raised dots | Neither | Dot 2 | Dot 4 | Both |
|---|---|---|---|---|
| 1 | A | B | C | F |
| 1, 3 | K | L | M | P |
| 1, 5 | E | H | D | G |
| 1, 3, 5 | O | R | N | Q |

Train on three rows, freeze all preprocessing and both affine readouts, and predict every example in the fourth. Rotate the held-out row. The models receive only recorded features. The alphabet key defines the targets and the splits.

## What the pilot found

- **Generalization.** With 24 recorded channels, the sum decoder scored 67.1% on new samples of familiar letters and 44.5% on entirely unseen letters. The latter is below the 50% constant baseline. Joint accuracy averaged 27.8% when each letter received equal weight. A model fitted to a separate eight-channel recording scored 62.7% on unseen-letter XOR. Differences in recording and channel count prevent attributing this gap to pooling alone.
- **A possible shortcut.** The mean of eight delay fields recovered the alphabet index modulo nine on 1,300 of 1,300 inputs across held-out alphabet bands. On the 791 complete inputs from the 16 selected letters, a decoder using that mean alone scored 68.75% on unseen-letter XOR. A fixed layout could contribute. The files cannot identify what caused the timing pattern.
- **A useful failure.** Subtracting each sample’s mean delay improved the 32-feature input score on this pair from 53.1% to 64.8%. Across all six pairs it averaged 58.2% versus 58.8% for raw input. The equal-dot-count contrast was negative. Treating timing as relative is a hypothesis for a fresh sensor test.
- **Systems.** A progressive reader reproduced both full integer decisions on every one of 791 records, stopping early on 515. It read 11,588 logical bytes versus 12,659 packed bytes. A fixed order optimized on training data used 11,606. Only 18 bytes separated it from adaptive routing. The [proof and cost model](bounds.md) explain why that distinction matters.

## What the recordings can tell us

[Liu et al., §§2.3.1–2.3.3](https://doi.org/10.3389/frai.2026.1800219) counted threshold events from 10 to 510 ms after the trigger. The [timing audit](protocol.md#5-timing-diagnosis) found that all eight stored delays exceeded 10 ms in 1,000 of 1,300 inputs. If the delay fields use the recording clock, excluding the first 10 ms alone would leave later stimulation onsets in the window. The files cannot establish clock alignment or whether artifacts contributed to the counts.

The [coverage audit](protocol.md#1-what-counts-as-an-example) also found uneven exclusions. Six of the nine incomplete inputs in the 16-letter subset came from the deepest indentation. Equal weighting of letters leaves that imbalance in place.

This exploratory analysis measures what a software decoder can recover from the released tables. It cannot demonstrate learning in tissue, live arithmetic or hardware energy savings. The [iCub follow-up](icub.md) tests the timing hypothesis on a robotic fingertip.

## Two limits you can check

For the [repeating index on these 1,300 inputs](protocol.md#6-the-exact-timing-limit-on-these-samples), the optimal worst-case error tolerance of a classifier using only the mean delay has a sharp boundary. Below 2.200 ms midpoint cuts suffice. At exactly 2.200 ms a D and an E can give the same value. This proof uses the full set of recorded ranges. It is separate from the held-out scores. Try the timing slider in the report.

In a separate [dimensionless two-channel example](saturation.md), the measurements are the exact bit count and a saturating feature. For a rate parameter from 0.6 through 1.4, a fixed affine sum decoder succeeds uniformly exactly when the allowed absolute noise in the second feature is strictly below 5/312. The midpoint proof covers *every* affine sum head under these assumptions. The short script uses exact rational arithmetic. These constants are illustrative.

## Reproduce

Use Python 3.12 and NumPy. A CPU is sufficient. From the extracted repository root on macOS or Linux, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m brailleshift report
python extensions/saturation.py
python verification/timing_bound.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. The report command renders saved aggregates. To recompute them, read [the data terms](../NOTICE.md) and run the following for non-commercial research.

```sh
python -m brailleshift fetch
python -m brailleshift run
python verification/timing_bound.py --data data --result results/results.json
python verification/independent_replay.py --result results/results.json
python verification/compare.py example/results.json results/results.json
```

The downloader checks SHA-256 for all six Bristol files and refuses a changed version. If the server is unavailable, put a matching copy of the [Bristol release](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l) under `data/` with its original subfolders or the six CSVs flat. Use `--data PATH` for another directory. No source recordings ship with the project.

| File | What to inspect |
|---|---|
| `results/index.html` | Four interactive letter groups, 12 views, timing probes and three read traces |
| `results/folds.csv` | Per-group counts, held-out scores and signed contrasts |
| `results/summary.csv` | Values as fractions, with blank cells for inapplicable tests |
| `results/results.json` | Source hashes, audit, individual letter scores, model settings and schedule certificates |
| `verification/independent_replay.py` | Independent reconstruction using least squares, forward dynamic programming and exact rational priorities |

## What is new here?

The [original study](https://doi.org/10.3389/frai.2026.1800219) and [Mills’s preprint](https://doi.org/10.5281/zenodo.22150332) already compare electrical inputs with organoid responses for letter recognition. This release changes the question to a held-out dot rule, tests a repeating timing cue and audits how cheaply a reader can reproduce the resulting decisions. The contribution is this reproducible comparison. [Prior work and scope](related.md) document precedents for each method.

**Data attribution.** Benjamin Ward-Cherrier, Tianyi Liu and Hemma Philamore (2026), [Encoding Tactile Stimuli for Braille Recognition with Organoids](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l), University of Bristol. Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/). See [NOTICE](../NOTICE.md) for scope and provenance.
