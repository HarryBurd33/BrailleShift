# BrailleShift

**Can a tactile decoder recognize a two-dot rule on Braille letters it has never seen?** Across two robotic recording sets, a model that estimated the dots separately got more test scans right. A direct decoder won both comparisons when positive and negative cases carried equal weight.

**[Open the interactive dashboard](https://harryburd33.github.io/BrailleShift/)** · [40 Hz study](docs/decoding.md) · [100 Hz replication](docs/replication.md) · [Organoid pilot](docs/bristol.md) · [C benchmark](native/README.md) · [Checks](https://github.com/HarryBurd33/BrailleShift/actions/workflows/tests.yml)

![Dot model minus direct XOR accuracy in percentage points. Ordinary scores favor the dot model by 5.65 and 14.10 at 40 and 100 Hz. Balanced scores favor the direct model by 5.06 and 7.74.](docs/ranking.svg)

## Why the ranking flips

We trained on 16 letters and tested on the other ten. Both decoders predict **XOR** (exactly one of dots 2 and 4 is raised) and **AND** (both are raised). The direct model learns those outputs. The dot model receives separate dot labels and applies the rule in software. Each recording set gets fresh fits.

Only **V, X and Y** have a positive XOR label on the test. Always answering no gets 70% ordinary accuracy but only 50% balanced accuracy. We published the [first decision rule](https://github.com/HarryBurd33/BrailleShift/blob/c03707079a152668065fc70eea66c2df40ce1dcd/docs/holdout-plan.md) and [replication rule](https://github.com/HarryBurd33/BrailleShift/blob/83508df2d9447791795a44956818e0f8b6287615/docs/replication-plan.md) before scoring their respective test sets.

| Raw scans | Correct XOR, direct → dots | Balanced XOR, direct → dots | Both outputs correct, direct → dots |
|---|---:|---:|---:|
| [40 Hz · 2,000 test scans](decoding/predictions.csv) | 1,033 → 1,146 | 62.65% → 57.60% | 43.90% → 51.50% |
| [100 Hz · 1,000 test scans](replication/predictions.csv) | 577 → 718 | 68.36% → 60.62% | 56.70% → 69.80% |

At 40 Hz, both raw models trailed the 70% ordinary constant. The dot model passed the 50% joint floor twice and missed the required five-point balanced lead twice. A simple 12-feature change summary had the highest balanced XOR in both studies, but only 30.45% joint accuracy in the first. [All comparisons](docs/decoding.md#every-specified-comparison) include nonlinear and matched-width controls.

**Try it in one minute.** Switch between the observed and balanced case mix, then change the recording set. [Inspect V, X and Y](https://harryburd33.github.io/BrailleShift/#inspect). The dot model went from 9% to 96% on V and from 83% to 0% on Y. At 40 Hz it got 14 of its 18 correct V answers by misreading both dots.

The 7,800 alphabet scans include training data. The two ten-letter tests account for 3,000 of them. The same three letters are positive in both. These are repeated measurements of ten test patterns. Changing sensor, recording length and sample count together prevents a causal claim about frequency.

## From organoid recordings to an engineering test

- **What motivated the benchmark?** In an exploratory [Bristol reanalysis](docs/bristol.md), a 24-channel readout scored 67.1% on familiar letters and 44.5% on unseen ones. A timing cue in the inputs motivated a [3,200-scan iCub test](docs/icub.md). Centering time removed a clock dependency and failed to improve accuracy. The original [plan](docs/transfer.md) and [predictions](icub/predictions.csv) are preserved.
- **Can a reader stop early?** A [C11 implementation](native/README.md) matched both full integer decisions on all 791 Bristol records. Adaptive ordering saved just 18 logical bytes over a training-optimized schedule. It took **3.85× as long** in the [saved warm CPU benchmark](native/example.json). The [exact bound](docs/bounds.md) explains how little room remained.

The analyses use prerecorded data. The supplied logic runs in software. Matching a model's output can preserve its mistakes. Nothing here demonstrates learning in tissue, clinical performance or energy savings.

## Reproduce the results

The [dashboard](docs/index.html) is a single file that also works offline. To run the code, use Python 3.12 from a checkout. NumPy is the only Python runtime dependency. No GPU is needed.

```sh
git clone https://github.com/HarryBurd33/BrailleShift.git
cd BrailleShift
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verification/reproduce.py --with-v2
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. The tests use bundled results and synthetic fixtures. C replay tests require a POSIX C compiler and skip if unavailable. The last command downloads about 193 MB from Zenodo, checks the pinned hashes, recomputes the results and compares individual decisions against separate numerical implementations. Omit `--with-v2` for the 26 MB first archive only.

| What to verify | Entry point |
|---|---|
| Reproduce offline with previously downloaded data | `python verification/reproduce.py --archive PATH_TO_ZIP --v2-archive PATH_TO_PKL` |
| Inspect the second solver and label checks | [First set](verification/independent_decoding.py) · [Replication](verification/independent_v2.py) · [CAD audit](verification/audit_icub.py) |
| Recompute the Bristol study under its separate data terms | [Instructions](docs/bristol.md#reproduce) · [Timing and missingness](docs/protocol.md) |
| Check every C decision and benchmark locally | [Build, run and timing scope](native/README.md#repeat-from-the-repository-root) |
| Rebuild the figure and dashboard | `python -m brailleshift.rank_figure` and `python -m brailleshift.dashboard` |
| Test the dashboard in Chrome | [Browser and release checks](verification/README.md) |

## Attribution and scope

The project uses [Müller-Cleve and IIT's 40 Hz](https://doi.org/10.5281/zenodo.7050094) and [100 Hz](https://doi.org/10.5281/zenodo.13841759) tactile recordings under CC BY 4.0. The Bristol pilot uses [Ward-Cherrier, Liu and Philamore's University of Bristol data](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l). Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/).

OpenAI Codex assisted with the analysis code, tests, figures and documentation. Raw recordings are excluded. See [provenance and reuse terms](NOTICE.md), [related work](docs/related.md) and the [changelog](CHANGELOG.md).
