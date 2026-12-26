# Next experiment · Does relative timing transfer to a different sensor?

**Status — proposed, no performance scores collected.** A useful follow-up tests a representation inspired by the pilot on a separate robotic fingertip. It creates new evidence even if the representation fails. Freeze this plan in a dated commit before comparing outcomes.

## First hour

1. Reproduce the main benchmark and confirm the independent byte check. Draw the ABCF truth table from the dot positions and explain how one number can score 68.75% on the unseen XOR task.
2. Download the [25.9 MB iCub ZIP from Zenodo](https://zenodo.org/records/7050094/files/reading_braille_data.zip?download=1) to `data/reading_braille_data.zip`. See [terms](../NOTICE.md).
3. Audit the file and optionally export a local array.

```sh
python extensions/icub_check.py data/reading_braille_data.zip
python extensions/icub_check.py data/reading_braille_data.zip --out data/icub.npz
```

The archive contains a serialized object. The adapter pins the published archive and member hashes and inspects static numeric buffers with [pickletools](https://docs.python.org/3/library/pickletools.html). It never executes the pickle. Different bytes must be reviewed separately. Read the export with `np.load("data/icub.npz", allow_pickle=False)`. The keys are `X` (5,400 × 51 × 12), `labels` (A–Z and Space) and `repetitions` (0–199 within label). The [study](https://doi.org/10.3389/fnins.2022.951164) describes 40 Hz sampling. Use only the original capacitance records. Multiple encodings of the same scan are not more trials.

## Write down a prediction

Will removing a common timing origin help a small model recognize the same dot rule across letters? The outcome is a sensor-algorithm test. **Only the feature idea transfers.** The Bristol weights and the biological measurements are not reused.

Keep A–H and K–R, 3,200 scans. Reuse ABCF, KLMP, EHDG and ORNQ. For each of 12 tactile sensing elements, take the absolute successive differences of its 51 amplitude samples. This gives 50 nonnegative changes per element.

- Let A be the sum of changes per element. Let T be the average change time weighted by those changes, using times 25, 50, …, 1,250 ms.
- Let G be the corresponding weighted time across all elements. For inactive elements take T = G, and take G = 0 for a completely inactive scan.
- Let D = T − G. Add the same offset to all timestamps of an active scan and D stays fixed. Verify with ±100 ms without cropping or shifting the measured amplitudes.

## Freeze five comparisons before scoring

Use the same train-only weighted standardization, ridge penalty 0.1, independent heads, rule labels and fold definitions as the pilot. Fit every model afresh. Accuracy is averaged within each letter first.

| Inputs | Features | What the comparison tests |
|---|---:|---|
| A | 12 | Amount of change alone |
| G | 1 | A single timing cue |
| A and T | 24 | Timing before centering |
| A and D | 24 | **Primary candidate**, same number of parameters |
| A and D with one shared random permutation of the 12 timing channels across all examples | 24 | Implementation control. Reordering features must preserve ridge predictions. |

Use A and T as the designated matched-width baseline. Computing the weighted global time adds preprocessing and depends on A, so record its cost separately. For this proposed project, call the feature useful only if A and D improve mean unseen-letter XOR by **at least 5 percentage points over the strongest of the first three baselines**, beat that same baseline on at least three of the four groups, and reduce joint accuracy by no more than 2 points. These are proposed engineering thresholds. They carry no statistical guarantee. Show every arm, even if one simple baseline wins. Report the other five dot pairs separately to reveal specificity.

A deeper follow-up can compare 12 amplitudes plus 66 pairwise timing distances against the same number of pairwise amplitude distances. Mark it exploratory and do not replace the primary candidate with the best post hoc variant.

## What to contribute

- Implement your own feature extractor, test offset invariance, label isolation, all-zero scans, and numerical agreement under feature permutation. Write down what the classifier can use before looking at results.
- Release the configuration, split table, aggregate scores by letter and group, a figure, and one trace explaining a failure. Explain how 40 Hz limits a timing claim.
- For an additional engineering result, port the byte reader to a compiled language, generate test vectors from the included synthetic tests, and compare measured end-to-end cost with the best fixed and full reads. A tie or loss is a valid result if the measurement is sound.

**Failure condition.** If centering is invariant but provides no predictive improvement, distinguish the algebraic guarantee from the failed empirical hypothesis. If another feature appears promising, record it as a new hypothesis requiring another split or dataset.
