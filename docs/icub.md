# Does relative timing transfer to an independent tactile sensor?

**Result · The proposed improvement failed all three criteria.** A fixed decoder trained on centered timing got 50.78% of the unseen-letter XOR decisions right. Two simpler baselines tied at 51.16%. The useful distinction is between invariance to a change of time origin and accuracy on a different letter.

The [original plan](transfer.md) and [execution settings](analysis-lock.json) are preserved exactly as they stood before scoring. Their prospective language is historical. Local Git commit `b0179c1`, tagged `icub-protocol-v1`, records the decision. This is a local analysis record without an external preregistration or timestamping service.

A [later test](decoding.md) asked a different question. Can predicting the dots separately help even when direct linear XOR fails? The original comparison, including its negative result, is preserved here.

## Question and evidence

The [Bristol analysis](bristol.md) suggested removing an absolute timing cue. Here the data come from a separate [robotic fingertip study](https://doi.org/10.3389/fnins.2022.951164). The only shared idea is that relative timing might improve generalization. No organoid measurements enter the iCub models. Nothing is trained jointly across datasets.

The [source archive](https://zenodo.org/records/7050094) contains 5,400 scans covering A–Z and Space. Dots 2–5 span a complete four-bit cube for A–H and K–R. We kept all 200 repetitions of each of those 16 letters. Every one of the 3,200 scans receives one held-out prediction per feature set and pair. A separate static inspection verified the order of the labels and repetitions, the shape and the sensor buffers without executing the serialized object. The released 3D design files matched the dot key for all 26 letters and a blank Space. This validates the digital designs only. No two selected scans were exactly equal. This cannot rule out correlated trials.

For each group below, the other three supply 2,400 training scans. The decoder receives only features derived from touch samples. The target dot combinations within each row are 00, 10, 01 and 11 in that order.

| Held out | Global time G | Raw timing AT | Centered timing AD | AD minus G |
|---|---:|---:|---:|---:|
| ABCF | 434 | 389 | 386 | −48 |
| KLMP | 393 | 464 | 463 | +70 |
| EHDG | 401 | 378 | 380 | −21 |
| ORNQ | 409 | 406 | 396 | −13 |
| **Correct XOR out of 3,200** | **1,637** | **1,637** | **1,625** | **−12** |

## What counts as a pass

The strongest baseline is selected by pooled primary XOR accuracy. A tie follows the fixed order A, G, AT. G therefore wins the tie with AT. A win within a group requires strictly more correct XOR decisions than that same baseline. Joint accuracy requires the sum and carry to be correct together.

| Condition for AD relative to G | Required | Observed | Outcome |
|---|---:|---:|---|
| Extra correct XOR decisions | ≥160 | −12 (−0.375 points) | Fail |
| Group wins | ≥3 of 4 | 1 of 4 | Fail |
| Net correct joint decisions | ≥−64 | −80 (−2.500 points) | Fail |

These are engineering criteria. The measurements do not justify treating repeated scans as independent biological replicates. The training sets overlap. This analysis does not establish that centering is universally harmful.

## Models and controls

Each scan contains 51 time samples from 12 sensing elements at 40 Hz. For each element take the absolute change between successive samples. Let A be its sum, T the change-weighted mean time using 25, 50, …, 1,250 ms, and G the corresponding weighted time pooled across all 12 elements. D = T − G. For a flat channel set T = G. All 3,200 scans have some activity, although 1,621 have at least one flat element. In total 2,573 of 38,400 traces were flat. None were discarded. At 40 Hz the sample interval is 25 ms. A fractional weighted mean does not establish sub-sample timing precision.

| Features | Width | XOR correct | Joint correct | Balanced AND | Invalid (1,1) |
|---|---:|---:|---:|---:|---:|
| A · amount alone | 12 | 1,612 | 1,152 | 47.52% | 4 |
| G · global time | 1 | 1,637 | 1,319 | 50.00% | 0 |
| AT · amount and raw times | 24 | 1,637 | 1,234 | 49.35% | 55 |
| AD · amount and relative times | 24 | 1,625 | 1,239 | 50.27% | 50 |
| AD with fixed timing permutation | 24 | 1,625 | 1,239 | 50.27% | 50 |

A constant XOR prediction scores 50%. Always calling the pair (1,0) also gets 1,600 joint decisions right, more than any arm here. This is poor evidence for recovering both bits. Balanced AND averages the two class recalls, so the more common zero class cannot dominate it.

Every fold uses training-only means and population standard deviations, equal weight per letter and separate ridge regressions with average squared loss, penalty 0.1 and a free intercept. Scores greater than 0.500000000001 map to one. Fixed reordering of timing columns preserved every decision. It checks implementation symmetry. It does not destroy timing information.

**Cost accounting.** Given channel sums and first moments, G needs two 12-element sums and one division on an active scan. Computing D then adds 12 subtractions. In this implementation both AT and AD already use G to fill inactive channels. Consequently the incremental centering cost over AT is 12 subtractions per scan, 38,400 for the cohort. Both arms fit 24 inputs per head. This is an operation count without device timing or energy measurements.

## What changed

- Against G, AD corrected 769 errors, introduced 781 and left 1,650 XOR answers unchanged. On A it got 19/200 right versus 148/200 for G. On B it got 186/200 versus 90/200. Dropping one letter from the saved predictions, without refitting, changes the net difference from −108 to +117 across omissions. This sensitivity check is descriptive.
- Against the equally wide AT, AD corrected 106, introduced 118 and left 2,976 unchanged. It won one group and gained five joint decisions. The primary XOR criterion still fails.
- In the first error selected by the plan, A repetition 0 from ABCF, both targets were zero. The centered model scored 0.729 for XOR and 0.587 for AND. The impossible pair (1,1) is permitted by the two independent heads. The fourth element had zero change versus a training mean of 67.48, adding 0.164 to the XOR score. The third element had 240 versus 151.00, adding 0.150 to the carry score. In [the trace](../icub/results.json), add each of 24 two-component terms to the fitted score at the training mean to reconstruct both outputs. The terms describe model behavior. They cannot identify biological or mechanical causes.

## Exploratory stress test

For each frozen fold, shift the origin of every test timestamp without cropping or changing any amplitudes. As planned, centered features changed by less than 0.000000001 ms under either shift. Counting downstream flips for the other models was an additional analysis introduced after primary scoring.

| Offset | A flips | G flips | AT flips | AD flips |
|---|---:|---:|---:|---:|
| −100 ms | 0 | 1,378 | 388 | 0 |
| +100 ms | 0 | 1,428 | 375 | 0 |

These are changes in the XOR decision compared with the unshifted test scan. Adding a constant to both T and G cancels exactly in D before numerical rounding. A is invariant too. Changing timestamps is different from physically changing scan speed or force.

## Other dot pairs

Correct XOR decisions per 3,200 scans, refitting the model and rebuilding the four groups for each pair. All rows use the same underlying scans. Only 2 and 4 determine the verdict. The permuted control matched AD throughout.

| Dots | A | G | AT | AD |
|---|---:|---:|---:|---:|
| 2, 3 | 1,677 | 1,718 | 1,705 | 1,714 |
| **2, 4** | **1,612** | **1,637** | **1,637** | **1,625** |
| 2, 5 | 1,851 | 1,671 | 1,849 | 1,853 |
| 3, 4 | 1,913 | 1,649 | 1,866 | 1,862 |
| 3, 5 | 1,795 | 1,617 | 1,743 | 1,735 |
| 4, 5 | 2,123 | 1,746 | 2,179 | 2,197 |

For dots 4 and 5, AD beat the strongest baseline by 18 decisions, or 0.5625 percentage points. No tested pair reached the five-point threshold.

## Reproduction and scope

Follow the [quick start](../README.md#reproduce-the-results). The [independent fit](../verification/independent_icub.py) builds targets from Unicode Braille, calculates features by stepping through samples and fits augmented least squares. The [shift verifier](../verification/check_shift.py) compares all 16,000 pairs of primary predictions and all 30 shift measurements. Both use the same pinned loader as the main run. A separate [archive audit](../verification/audit_icub.py) checks that loader’s assumptions.

[Fold results](../icub/scores.csv) · [Letter results](../icub/letters.csv) · [Every primary prediction](../icub/predictions.csv) · [Attribution](../NOTICE.md)
