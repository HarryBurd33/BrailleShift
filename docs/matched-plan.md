# Exploratory refits on four-letter groups

This is a local decision record written before running these refits. Both existing archives and their earlier answers have already been studied. These checks explore two patterns noticed after scoring. They cannot constitute independent confirmation or change the earlier verdicts.

## Inputs and folds

Use the [40 Hz](holdout-plan.md) and [100 Hz](replication-plan.md) sources, pinned hashes, sample order and exclusions from the original studies. Exclude Space. Check exact duplicates and overlap between training and test traces. For each recording set, fit a new model for each of four separate test groups. Train on every repetition of the other 22 letters. No test letter enters its own fit or scaling.

| Block | Separate test groups | Reason for the grouping |
|---|---|---|
| Matched | K M U X and O N Z Y | In each group only dots 4 and 6 vary. Both groups lack dot 2. |
| Balanced | A B C F and E H D G | Each group covers all four states of dots 2 and 4, including both raised. Dot 6 is always down. |

Use the original train-only standardization, equal weight per letter, average-loss ridge penalty 0.1 and free intercept. A score must exceed 0.500000000001 to predict one. Fit the raw direct gate heads, raw dot heads followed by software logic and a direct model on the 12 sums of absolute successive changes. On raw direct predictions only, compare giving priority to AND or XOR when the pair is (1,1). The former maps it to (0,1), the latter to (1,0). Leave all other outputs unchanged. Do not choose a policy using held-out scores.

## What to report

1. For each matched family and each archive, compute dot-4 sensitivity with dot 6 up and down, the difference (up minus down), and false positive rates as a control. Also report the pooled matched counts. Negative sensitivity differences in both families on both archives support the proposed descriptive direction. A tie or reversal weakens it. The backgrounds and their availability in training limit any causal interpretation.
2. Pool predictions separately for each block within each archive. Report impossible direct pairs, ordinary XOR, balanced XOR (mean class recall, only where both classes are present) and joint accuracy. Compare the same rows across policies. The matched block has no positive AND targets, so it cannot estimate AND sensitivity. Report the balanced block separately even if it disagrees.
3. Retain all individual decisions. Count each scan once in these new test folds, keeping these totals separate from earlier analyses. Repeated letters, overlapping training sets and post hoc choice of folds preclude a trial-level independence claim. No tuning or significance test is planned.

A fresh assessment requires new recordings, acquisition order controls and sessions held out in full. See the [data sources and terms](../NOTICE.md).
