# Verification guide

Run commands from the repository root after [installing NumPy](../README.md#reproduce-the-results).

## What each check proves

| Check | Coverage | Shared dependency |
|---|---|---|
| `python -m unittest discover -s tests -v` | Synthetic controls, fixed split and boundary cases, damaged inputs, cross-file consistency and C agreement | Bundled summaries and predictions |
| `python verification/reproduce.py` | 40 Hz archive and digital designs, all 120 original folds and 80 letter summaries, 32,000 original decision bits and all 166,400 follow-up prediction bits | Both solvers use the pinned reader. The static archive audit checks it separately. |
| `python verification/reproduce.py --with-v2` | Also checks the 1,000-row 100 Hz table, including 12,000 prediction bits, and runs both exploratory checks below | Both 100 Hz solvers use one checked reader. Feature-space and trial-space solutions are separate. |
| `python -m brailleshift.matched ZIP PKL --check matched` | [Matched and balanced folds](../docs/matched.md), 4,800 rows and 57,600 output bits | Same archived scans and folds, alternate solvers and Unicode labels |
| `python -m brailleshift.transfer ZIP PKL --check transfer` | [Frozen transfer](../docs/frozen-transfer.md), 6,000 rows and 36,000 output bits | The two solvers share the change features. Within-set controls match earlier results. |
| [Decision lab](../docs/decision-lab.md) and [session scorer](../docs/new-sessions.md) | Recount original errors, or generate a prospective schedule and validate a complete prediction table | Session tests use synthetic fixtures. They cannot certify collection or model provenance. |
| [Embedded replay](../native/embedded.md) | Exercise a static C model and integrate an externally recorded meter trace | Host agreement and synthetic integration checks do not measure hardware energy. |
| `python verification/paired.py icub/predictions.csv` | Recounts corrections, new errors and per-letter sensitivity from saved decisions | No refitting |
| [Bristol instructions](../docs/bristol.md#reproduce) | Rebuilds the pilot and repeats the schedule and timing proofs | Requires the six pinned Bristol CSV files |
| [Native benchmark](../native/README.md) | Matches every decision and byte count before timing warm C batches | Uses the Python model parameters and packet format |

A successful replay means the implementation reproduced the recorded result. The scientific decision can still be **FAIL**. The scripts return a nonzero exit status on a verification error. Do not use Python's `-O` flag for the proof checks.

The three original checks cover 210,400 output bits. The two follow-ups add 93,600 comparisons on reused scans, including outputs derived by logic. Those numbers count software checks. They do not increase the number of independent samples. Offline builds require the two pinned trace audits to have exactly zero duplicate rows and zero shared traces. Only the archive replay measures those quantities from the input arrays.

The [first archive](https://doi.org/10.5281/zenodo.7050094) is cached in `data/reading_braille_data.zip`. The optional [second file](https://doi.org/10.5281/zenodo.13841759) is cached in `data/data_braille_letters_0.0.pkl`. Neither file is deserialized as a Python object. The loaders inspect static descriptors after hash verification. They intentionally reject different releases. The default cache and generated `results/` directory are ignored by Git.

## Browser checks

Use Node.js 20 or newer and an installed Chrome browser. Playwright Core and axe-core are development dependencies. They do not ship in the dashboard.

```sh
npm ci --prefix verification --ignore-scripts
npm test --prefix verification
node verification/dashboard.cjs https://harryburd33.github.io/BrailleShift/
```

Set `CHROME_BIN` to use a specific Chrome or Chromium executable. The first test opens the generated local file. The second tests the deployed site against this checkout's predictions, so run it on the deployed revision. Both cover 320, 390, 820 and 1,366 pixel widths, keyboard focus, the class-mix control, every letter, disagreement navigation, timing and byte traces, export contents and browser errors. At 320 px the suite checks all 6,200 displayed prediction rows and all 202 slider settings against the CSV files. It also verifies the next disagreement from each eligible repetition, including wraparound. The suite runs an automated accessibility scan at the smallest and largest widths. Manual testing with assistive technology remains valuable.

## Rebuild from bundled data

```sh
python -m brailleshift report --out example
python -m brailleshift.rank_figure
python -m brailleshift.dashboard
git diff --exit-code -- example docs
```

## GitHub checks

Pushes and pull requests trigger the [offline suite](../.github/workflows/tests.yml) on Linux, macOS and Windows plus the browser checks on Linux. The [manual run](https://github.com/HarryBurd33/BrailleShift/actions/workflows/tests.yml) runs the Python and C tests on Linux and downloads both tactile sources for the full reproduction. It can start independently of the platform matrix. Choose **Run workflow** on the desired branch to repeat it. No job downloads the separately licensed Bristol data. Pages serves `docs/index.html` directly from main.
