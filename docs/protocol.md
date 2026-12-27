# Experimental protocol

This is an exploratory pilot. The [second-sensor study](icub.md) is reported separately. Both analyses use public, prerecorded data. The research question concerns **access to a dot rule through a constrained readout**.

## 1. What counts as an example

[The Bristol release](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l) includes encoded tactile inputs, separate eight-channel measurements and a combined 24-channel response table. See the [publisher’s schema](https://data.bris.ac.uk/datasets/19qmlywobvl3u22pzo67z3bc6l/readme.txt). [Liu et al., §§2.3.1–2.3.3](https://doi.org/10.3389/frai.2026.1800219) describe threshold events counted from 10 to 510 ms after the trigger. The authors excluded the first 10 ms to reduce immediate stimulation artifacts. These totals cannot resolve event times, identify individual neurons or establish which events arose from neural activity. [Section 5](#5-timing-diagnosis) checks how that exclusion compares with the stored delays.

| View | Whole alphabet | 16-letter analysis | Rule |
|---|---:|---:|---|
| Electrical input | 1,300 samples | 800 | Group by letter and trial, require eight distinct regions |
| Complete input | 1,286 | 791 | Exclude trials with any missing field, including all eight duration fields in 14 samples |
| Released combined responses | 1,287 | 792 | Audit by letter and trigger against all three eight-channel files |
| Complete combined responses | 1,286 | 791 | Exclude R trigger 51, since only the middle block has source data |
| Separate recording | 1,286 | 791 | Independent readout fitted to channels 32–39, kept apart from the 24 channels |

The source files match the combined values for every supported block. Two all-zero blocks on R51 have no source rows. A genuine measured zero would be retained. The pilot does not infer a correspondence from row order. For each view, compare separate fits and equal-weight letter summaries. Equal counts do not imply matched trials.

**Which inputs did the completeness filter remove?** Before filtering, each letter has ten trials at each of five indentation depths. Each trial contributes eight region rows. The [loader](../brailleshift/data.py) checks that the rows agree on depth and robot x position and counts the trial once. Neither field enters the decoder.

| Indentation depth | Incomplete inputs, all letters | Incomplete inputs, 16-letter subset |
|---|---:|---:|
| 0.0 mm | 0 / 260 | 0 / 160 |
| 0.1 mm | 3 / 260 | 3 / 160 |
| 0.2 mm | 1 / 260 | 0 / 160 |
| 0.3 mm | 2 / 260 | 0 / 160 |
| 0.4 mm | 8 / 260 | 6 / 160 |

Six of nine exclusions in the subset occur at the deepest setting. Giving each letter equal weight does not restore the original depth mix within that letter. All input models, including the delay-only XOR model, use the same complete trials for comparison. The separate timing audit keeps every trial with recorded delays. The depth table describes input coverage only. Assigning depths to response rows would require a verified link between the tables.

As a sensitivity analysis only, follow [Mills, §2.2](https://doi.org/10.5281/zenodo.22150332) and restrict to the intersection using trigger = trial index + 1 within letter. This yields 1,273 records overall and 783 in the cube. It changes unseen XOR from 44.49% to 44.42% for the 24-channel view and from 53.09% to 53.06% for the 32 inputs. The convention is a table alignment assumption. No concurrent acquisition or trial-wise biological effect is inferred.

## 2. Factorial split

In A–H and K–R, dot 1 is set, dot 6 is off, and dots 2–5 span all 16 combinations. For the primary pair 2 and 4, fix the remaining variable dots to make four groups. The order in each group is 00, 10, 01, 11. All repeated samples of one letter remain together in the unseen-letter evaluation.

| Test group | Dots 3, 5 | Complete examples per view | 24-channel XOR | Encoded XOR | Centered XOR |
|---|---|---:|---:|---:|---:|
| ABCF | 0, 0 | 197 | 33.65% | 54.48% | 70.50% |
| KLMP | 1, 0 | 199 | 50.34% | 46.77% | 77.46% |
| EHDG | 0, 1 | 200 | 50.00% | 52.50% | 61.50% |
| ORNQ | 1, 1 | 195 | 43.96% | 58.62% | 49.90% |

The familiar-letter comparison also holds out examples, but distributes repeated samples within each letter across four folds using seeds 752 through 756. Its average helps diagnose sensitivity to a different question. The two protocols have comparable training fractions and different letter diversity. Their gap is descriptive.

## 3. Fits and estimands

For each fold, training letter *l* has *n* samples. Give each sample weight 1 / (number of training letters × *n*). Calculate training-only weighted means and population standard deviations. Replace any scale below 1e-10 by 1. Fit an unpenalized intercept and coefficients W to minimize weighted squared error plus 0.1 times the sum of squared coefficients. Use separate columns for XOR, AND, dot 2 and dot 4. They do not share fitted parameters. The classifier calls 1 for a raw score above 0.5 + 1e-12. The small tolerance stabilizes ties. Keep scores unbounded for contrasts.

- **Primary** is the mean per-letter XOR accuracy. Each target class has eight letters, so this also balances target classes at the letter level. A constant answer scores 50%. An affine threshold on ideal bits can classify three of four XOR rows, but cannot separate both diagonal pairs because their convex hulls meet at the center.
- **Secondary** measures are balanced AND (mean of the positive and negative class recalls after equal weighting of letters), exact joint accuracy, invalid (1,1) frequency and individual dot accuracies. AND has 75% raw accuracy for constant zero. The majority joint output (1,0) scores 50%. The explicit logic comparison classifies the two dots and then applies XOR and AND in software. Its computation is supplied by the engineer.
- **Arms** include the combined counts, each constituent, a separate recording, total count, eight-channel block normalization (each count divided by 1 plus its block mean), full electrical inputs, centered inputs, all fields except timing, a single mean delay and centered inputs with all 528 upper-triangular products after scaling. The products make 560 features including 32 main effects. The 24-dimensional no-time arm matches response width. Equal width is not equal information.
- **Checks** report all six within-cube pairs, penalty values 0.01, 0.1 and 1.0, and per-letter results. No test score selects a hyperparameter. The six pair scores reuse data. Mean XOR over pairs is 58.83% on input and 58.17% with centering. The separate recording scores 62.74% on the primary pair. Pooling and additional recording sessions are separate issues.

## 4. Falsification

For each held group, let s be the mean raw XOR score of a letter. Record (s10 + s01 − s00 − s11) / 2. An additive representation has zero contrast even if thresholding achieves 75% accuracy. Nonlinear total strength can still make this contrast nonzero.

For a harder check, fit a new model on the ten characters outside D,H,L,M,F,O. All six test letters have three dots. Each individual dot occurs with equal frequency in the positive set D,H,L,M and negative set F,O. Any affine score on additive dot effects plus an arbitrary function of the total dot count has exactly equal group means. Compare positive mean minus negative mean. The centered input gives −0.450 and the combined response −0.412. Neither orders the groups in the desired direction. A positive contrast could also reflect the encoding, a complementary dot pair or a different interaction.

Each quartet permits six choices of two letters assigned XOR=1. Exhaust all 6⁴ = 1,296 combinations, preserving whole-letter labels and refitting the readouts. Ridge predictions are linear in the training targets, so multiplying fitted basis predictions by all assignment vectors is equivalent to explicit fitting. Tests independently verify the equivalence. For the response, 1,018 rules score at least as well as the chosen one. These counts compare tasks and have **no randomization-test interpretation**. Repeated trials, seeds, channels, and the four overlapping training sets do not create independent biological replicates. Show all four groups in place of a misleading trial-level confidence interval.

## 5. Timing diagnosis

[Liu et al., §§2.3.1–2.3.2](https://doi.org/10.3389/frai.2026.1800219) describe a board arranged in rows of 9, 9 and 8 letters and a mapped delay range up to 4,000 µs. The released `trigger_delay_us` values span 2,300–50,700 µs. Of 10,400 entries, 9,204 exceed 4,000 µs. We kept the stored values unchanged.

**Does the 10 ms exclusion cover the stored delays?** Compare each entry with 10,000 µs using a strict greater-than test. For each trial also subtract the smallest of its eight delays from the largest.

| Check | Observed |
|---|---:|
| Regional delay fields above 10 ms | 8,005 / 10,400 |
| Trials with at least one delay above 10 ms | 1,004 / 1,300 |
| Trials with all eight delays above 10 ms | 1,000 / 1,300 |
| Within-trial span, minimum / median / maximum | 0 / 400 / 600 µs |

If these delays describe actual pulse onsets relative to the recording trigger, the initial exclusion alone would leave many onsets inside the counting window. A different time origin or a transformation before delivery could change that interpretation. The tables cannot confirm either timing alignment or artifact contamination. Resolving this would take a delivery log aligned to the recording clock, time-resolved signals and a matched recording without tissue.

The [reproduction commands](bristol.md#reproduce) regenerate `audit.trigger_timing` and `audit.input_coverage` in [results.json](../example/results.json) from the hash-checked inputs. The [offline tests](../tests/test_bristol_audit.py) cover the cutoff, trial counts and missing durations.

**Does timing predict a repeating index?** Define slot as zero-based alphabet index modulo nine and band as integer division by nine. Leave one band out, standardize features on the other two, fit one centroid per slot, and choose the nearest using Euclidean distance. The single delay mean gives 450/450, 450/450 and 400/400. Counts give 221/1,286. This is a **proxy task**. The field `robot_x_mm` is 0.0 throughout. The release provides no comparison of the same letter at different board positions, so this result cannot identify a position effect.

In the offset stress test, keep the eight centered delays of each test input fixed. Add back the training means’ 10th, 30th, 50th, 70th and 90th percentiles, one scalar at a time. Count letters equally when measuring whether the XOR call varies among the five. The raw input changes on 32.61% and the centered input on 0%. Since (d + c) − mean(d + c) = d − mean(d), invariance is algebraic. Its predictive value remains empirical. No synthetic offset is applied to neural responses.

## 6. The exact timing limit on these samples

Consider a separate question **after inspecting the whole archive**. Each of the 1,300 examples supplies just one number, its mean delay in milliseconds plus an unknown additive error. The error may take either sign and vary by example. Can one rule always recover the repeating index when the absolute error is at most ε?

Group all unperturbed numbers by zero-based index modulo nine. The eight gaps from one group’s maximum to the next group’s minimum are 4.575, 4.700, 4.725, **4.400**, 4.975, 5.050, 4.775 and 4.725 ms. They are all strictly positive. Thus any two recorded means with different index labels are at least 4.400 ms apart.

- **Sufficiency.** Put a threshold at the midpoint of each gap. Every example is at least 2.200 ms from its nearest threshold. For ε < 2.200 ms no point reaches a boundary.
- **Necessity.** An observed D at 21.475 ms and an observed E at 25.875 ms have different indices. At ε = 2.200 ms both can yield 23.675 ms. A function of that single measurement must give one answer there, so perfect recovery is impossible. The same collision remains possible for any larger ε.

This is a sharp worst-case threshold over a **fixed finite set** for any scalar classifier. The eight midpoints use all the observations. They were never used to compute the held-out band scores. There is no bound here on letter identification, unseen samples, the learned centroid rule, neural responses, or error measured on the original device. A shared offset across an entire batch with access to other samples would be a different problem.

Run `python verification/timing_bound.py` for an exact fraction check on the included endpoints, or add `--data data` to reconstruct each of the 1,300 sample means directly from the hash-checked source. In the interactive report, move the timing slider through 2.200 ms to inspect the collision.

**Data attribution.** Benjamin Ward-Cherrier, Tianyi Liu and Hemma Philamore (2026), [University of Bristol dataset](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l). Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/). See [NOTICE](../NOTICE.md) for reuse conditions.
