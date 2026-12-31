# BrailleShift

**Which Braille decoder should a robot use?** On two recording sets, estimating dots first gave more correct answers than predicting the rule directly from raw readings. The order flipped when positive and negative cases counted equally. A much simpler model beat both on that measure and lost to the dot model when both answers had to be right.

**[Open the interactive dashboard](https://harryburd33.github.io/BrailleShift/)** · [Rebuild the scores](docs/decision-lab.md) · [Matched groups](docs/matched.md) · [Frozen transfer](docs/frozen-transfer.md) · [Checks](https://github.com/HarryBurd33/BrailleShift/actions/workflows/tests.yml)

![Dot model minus direct XOR accuracy in percentage points. Ordinary scores favor the dot model by 5.65 and 14.10 at 40 and 100 Hz. Balanced scores favor the direct model by 5.06 and 7.74.](docs/ranking.svg)

## Why the ranking flips

We trained on 16 letters and tested on the other ten. Both decoders predict **XOR** (exactly one of dots 2 and 4 is raised) and **AND** (both are raised). The direct model learns those outputs. The dot model receives separate dot labels and applies the rule in software. Each recording set gets fresh fits.

Only **V, X and Y** have a positive XOR label on the test. Always answering no gets 70% ordinary accuracy but only 50% balanced accuracy. We published the [first decision rule](https://github.com/HarryBurd33/BrailleShift/blob/c03707079a152668065fc70eea66c2df40ce1dcd/docs/holdout-plan.md) and [replication rule](https://github.com/HarryBurd33/BrailleShift/blob/83508df2d9447791795a44956818e0f8b6287615/docs/replication-plan.md) before scoring their respective test sets.

| Raw scans | Correct XOR, direct → dots | Balanced XOR, direct → dots | Both outputs correct, direct → dots |
|---|---:|---:|---:|
| [40 Hz · 2,000 test scans](decoding/predictions.csv) | 1,033 → 1,146 | 62.65% → 57.60% | 43.90% → 51.50% |
| [100 Hz · 1,000 test scans](replication/predictions.csv) | 577 → 718 | 68.36% → 60.62% | 56.70% → 69.80% |

At 40 Hz, both raw models trailed the 70% ordinary constant. The dot model passed the 50% joint floor twice and missed the required five-point balanced lead twice. See the [40 Hz study](docs/decoding.md) and [100 Hz replication](docs/replication.md).

**A simpler control changes the choice.** Sum the absolute changes in each of 12 sensors, then predict both gates directly. This model made fewer XOR misses and false alarms than the raw dot model on both tests. Its balanced XOR scores were 71.58% and 71.76%, yet its joint scores were only 30.45% and 60.30%. The [decision lab](docs/decision-lab.md) lets you assign a cost to each error and check your own counts.

**Try it in one minute.** Switch between the observed and balanced case mix, then change the recording set. [Inspect V, X and Y](https://harryburd33.github.io/BrailleShift/#inspect). The dot model went from 9% to 96% on V and from 83% to 0% on Y. At 40 Hz it got 14 of its 18 correct V answers by misreading both dots.

The 7,800 alphabet scans include training data. The two ten-letter tests account for 3,000 of them. The same three letters are positive in both. These are repeated measurements of ten test patterns. Changing sensor, recording length and sample count together prevents a causal claim about frequency.

## What survived a different test?

These exploratory checks reuse existing recordings. The two original verdicts stand.

- **Different training letters.** On the same 200 X and Y scans at 100 Hz, dot-4 detections rose from 2 to 199 with [22 training letters per fit](docs/matched.md). False alarms on O reached 91%. Changing training examples and sample size together leaves the cause unresolved.
- **Conflicting answers.** Direct regression can predict the impossible pair (1,1). Giving AND priority improved joint accuracy in the balanced groups but cost 49 correct XOR answers on the 40 Hz matched groups. [Inspect the conflicts](docs/matched.md#which-answer-should-survive-an-impossible-pair).
- **No refitting.** When the [12-feature direct model crossed recording sets](docs/frozen-transfer.md), balanced XOR fell 5.50 points from 40 to 100 Hz and 22.32 points in reverse, compared with fitting on the destination's training letters. The dot model on the same features stopped detecting one dot in each direction.

The [prospective robotic test](docs/new-sessions.md) includes a randomized schedule and scorer for eight future sessions with 37 patterns outside the alphabet and space. No new sessions have been collected.

## From organoid recordings to an engineering test

- **What motivated the benchmark?** In an exploratory [Bristol reanalysis](docs/bristol.md), a 24-channel readout scored 67.1% on familiar letters and 44.5% on unseen ones. A timing cue in the inputs motivated a [3,200-scan iCub test](docs/icub.md). Centering time removed a clock dependency and failed to improve accuracy. The original [plan](docs/transfer.md) and [predictions](icub/predictions.csv) are preserved.
- **Can a reader stop early?** A [C11 implementation](native/README.md) matched both full integer decisions on all 791 Bristol records. Adaptive ordering saved just 18 logical bytes over a training-optimized schedule. It took **3.85× as long** in the [saved warm CPU benchmark](native/example.json). The [exact bound](docs/bounds.md) explains how little room remained.

The analyses use prerecorded data. The supplied logic runs in software. Matching a model's output can preserve its mistakes. Nothing here demonstrates learning in tissue, clinical performance or energy savings. The [embedded benchmark](native/embedded.md) includes a host-checked C workload and a meter-trace analyzer. Board measurements are pending.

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
| Check the follow-ups | The two-archive command also verifies all [4,800 refit rows](matched/predictions.csv) and [6,000 transfer rows](transfer/predictions.csv). |
| Inspect the second solver and label checks | [First set](verification/independent_decoding.py) · [Replication](verification/independent_v2.py) · [CAD audit](verification/audit_icub.py) |
| Recompute the Bristol study under its separate data terms | [Instructions](docs/bristol.md#reproduce) · [Timing and missingness](docs/protocol.md) |
| Check every C decision and benchmark locally | [Build, run and timing scope](native/README.md#repeat-from-the-repository-root) |
| Rebuild the figure and dashboard | `python -m brailleshift.rank_figure` and `python -m brailleshift.dashboard` |
| Test the dashboard in Chrome | [Browser and release checks](verification/README.md) |

## Attribution and scope

The project uses [Müller-Cleve and IIT's 40 Hz](https://doi.org/10.5281/zenodo.7050094) and [100 Hz](https://doi.org/10.5281/zenodo.13841759) tactile recordings under CC BY 4.0. The Bristol pilot uses [Ward-Cherrier, Liu and Philamore's University of Bristol data](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l). Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/).

**[MIT](LICENSE) covers original software only.** Separate terms apply to the data and derived material, including the combined dashboard. OpenAI Codex assisted with the analysis code, tests, figures and documentation. Raw recordings are excluded. See [provenance and reuse terms](NOTICE.md), [related work](docs/related.md) and the [changelog](CHANGELOG.md).
