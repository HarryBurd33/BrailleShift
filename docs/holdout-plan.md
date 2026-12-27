# Ten letters outside the training cube

**Decision record before scoring the ten letters.** Can a decoder that estimates two dots separately and combines them with known logic transfer to the rest of the alphabet? This test follows model exploration on the original 16 letters. It does not change the [original timing experiment](icub.md). The [archive](https://doi.org/10.5281/zenodo.7050094) is public. Its shape, label order and buffers have already been checked. The letters and their dot labels are known. This is a same-archive test, with no sealed server, independent session or formal preregistration.

## Fixed data split

Fit once per model on all 3,200 scans of **ABCDEFGHKLMNOPQR**. Test on all 2,000 scans of **IJSTUVWXYZ**. Each letter has 200 repetitions. Exclude Space. Use the original 51 × 12 samples from the same [hash-checked loader](../extensions/icub_check.py) and [alphabet key](../brailleshift/model.py). Check counts, keys, finite samples and train/test overlap before scoring. Report any exact duplicate scans. Do not discard, replace or use test examples to select settings. No letter, repetition, file order or other metadata enters the features.

Predict whether exactly one of dots 2 and 4 is raised (XOR) and whether both are raised (AND). On the test set, UZ have neither, V has only dot 2, XY have only dot 4, and IJSTW have both. All training letters have dot 1 and lack dot 6. Each test letter differs in at least one of these respects. Absence of dot 1 predicts AND perfectly among the ten letters. Treat this as a structured distribution shift, with strong label correlations.

## Candidate and comparator

Flatten each scan in time-major order to 612 values. Standardize each feature using only training means and population standard deviations. Use scale 1 when the standard deviation is below 1e−10. Fit independent least-squares heads with an unpenalized intercept and ridge penalty 0.1 on the **average** loss. Give letters equal weight. Each has the same number of samples. Call a bit 1 only when its score exceeds 0.500000000001.

- **Candidate** — regress dot 2 and dot 4 separately, threshold each and apply XOR and AND in software. The training labels distinguish the two one-dot states and the logic is given.
- **Direct comparator** — regress XOR and AND separately and threshold each. Use identical scans, scaling, penalty, parameter count and training split. Keep even the invalid output (1,1).

## Decision rule

Primary metric is the mean of positive and negative XOR recall. The 600 positives and 1,400 negatives make raw accuracy misleading. Either constant decision gets 50% balanced accuracy. Joint accuracy is the fraction with both outputs correct. The best constant joint prediction is (0,1) at 50%.

Call this transfer test a pass only if **both** conditions hold.

1. Candidate balanced XOR accuracy is at least five percentage points above the larger of the direct score and 50%. Compare integer numerators `7 × true positives + 3 × true negatives` over 8,400. Require a gain of at least 420.
2. Candidate joint accuracy reaches at least the best constant joint score, or 1,000 correct out of 2,000.

These are engineering thresholds. Report the result even on failure, along with ordinary XOR accuracy, both recalls, joint accuracy, invalid counts, dot errors, per-letter results and paired predictions. Repeated scans are not independent letters. No trial-level significance test is planned.

## Secondary comparisons

Also report the following on both the original four folds and the ten-letter split. None can change the decision above.

- Fit direct and dot heads on total absolute change (12 inputs), change plus relative timing (24), and the 612 samples sorted independently within each sensing element. Sorting preserves the values and width while losing order and alignment.
- On the raw scans and the 24-input summary, compare the direct heads with a quadratic ridge using the standardized inputs plus all upper-triangular products including squares. Use the same penalty. Also recover a count from the two direct scores as XOR score plus twice AND score. Count is zero, one or two according to thresholds 0.500000000001 and 1.500000000001, with equality assigned to the lower count. Convert the count to the corresponding valid pair.

Model choice was informed by exploratory comparisons on the 16-letter cube, including alternative summaries, nonlinear features, dot labels, regularization and repetition blocks. Reusing those folds cannot independently validate a choice. This document fixes the question for the remaining letters. The [source credit and terms](../NOTICE.md) apply throughout.
