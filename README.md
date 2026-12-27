# BrailleShift

**Does a decoder learn a two-dot rule that works on unfamiliar Braille letters?** This repository tests that question on recorded organoid responses, their encoded inputs and a separate robotic fingertip dataset. It also checks how cheaply a reader can reproduce the model’s decisions, even when those decisions are wrong.

**[Open the interactive dashboard](https://harryburd33.github.io/BrailleShift/)** · [Experiment report](docs/icub.md) · [Every iCub prediction](icub/predictions.csv) · [Organoid pilot](docs/bristol.md) · [Read-cost proof](docs/bounds.md) · [Prior work](docs/related.md) · [Data terms](NOTICE.md)

## What happened on 3,200 tactile scans

The model predicts two bits from each scan. XOR is 1 when exactly one of Braille dots 2 and 4 is raised. AND is 1 when both are raised. All 200 scans of each test letter stay together. Each of four folds trains on 12 letters and scores the other four.

**Relative timing failed the primary test.** A decoder using the amount of change plus centered timing (AD) got 1,625 XOR answers right. Global time alone (G) and amount plus raw timing (AT) tied at 1,637. The rule fixed before scoring selected G for comparison.

![Relative timing versus global time. Net correct XOR predictions by held-out group were −48, +70, −21 and −13.](icub/comparison.svg)

The small gap hides many disagreements. AD corrected **769** of G’s errors and introduced **781** new ones. In an exploratory clock test, adding 100 ms to all test timestamps changed 375 of AT’s XOR decisions and zero of AD’s. The centering operation guaranteed stability under this particular shift. Its usefulness for prediction was a separate empirical question.

## Try it locally

Open [docs/index.html](docs/index.html) in a browser after downloading the repository. The file works offline. Change the baseline, select a letter, or move the test clock. The second half covers the organoid study, a noise threshold and byte-by-byte replay.

With Python 3.12, run the following from the repository root. NumPy is the only runtime dependency. A CPU is sufficient.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verification/reproduce.py
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1`. The tests use the bundled results and synthetic fixtures. The final command fetches the [25.9 MB iCub archive](https://zenodo.org/records/7050094), verifies it and writes to `results/icub/`. It checks every primary prediction and all 120 fold summaries with an independent implementation. For offline reproduction with a local ZIP, use `python verification/reproduce.py --archive PATH_TO_ZIP`.

| Question | Where to look |
|---|---|
| What was fixed before scoring? | [Archived plan](docs/transfer.md) and [machine-readable settings](docs/analysis-lock.json), Git tag `icub-protocol-v1` |
| How do I challenge the result? | [All folds](icub/scores.csv), [all letters](icub/letters.csv), [failure trace and settings](icub/results.json) |
| What changed per scan? | Run `python verification/paired.py icub/predictions.csv` |
| Can I repeat the organoid study? | [Bristol instructions](docs/bristol.md#reproduce) and [analysis protocol](docs/protocol.md) |
| Can I regenerate the dashboard? | Run `python -m brailleshift.dashboard` to rebuild it from the included results |
| What are the mathematical limits? | [Timing margin](docs/protocol.md#6-the-exact-timing-limit-on-these-samples), [affine readout](docs/saturation.md), [progressive reads](docs/bounds.md) |

Pushes and pull requests run the offline checks. A manual run of the Reproducibility workflow also downloads and verifies iCub. GitHub Pages serves the self-contained report from `docs/index.html` on the main branch.

## Why these experiments go together

The [Bristol pilot](docs/bristol.md) found a repeating timing cue and a 22.6-point decrease in XOR accuracy when the 24-channel decoder faced entirely unseen letters. The iCub experiment tested whether removing a shared timing origin helped on another sensor. Only the idea carried over. The data, features and fitted weights were separate.

A second engineering question asks whether adaptive reading buys much over a well-chosen fixed order. Across 791 organoid records the adaptive reader saved 1,071 logical bytes versus full reads and just 18 versus the trained fixed order. It matched every full integer decision. Those numbers describe stored data access. They cannot establish energy savings, biological arithmetic or learning in tissue.

## Attribution and reuse

- Simon F. Müller-Cleve and Istituto Italiano di Tecnologia (2022), [Tactile Braille Letters Dataset](https://doi.org/10.5281/zenodo.7050094), CC BY 4.0. This project derives features, scores and predictions.
- Benjamin Ward-Cherrier, Tianyi Liu and Hemma Philamore (2026), [University of Bristol dataset](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l). Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/).

This AI-assisted release excludes raw recordings. See [NOTICE](NOTICE.md) for software provenance and reuse conditions. The new analyses and conclusions are the responsibility of this project.
