# What if we cannot refit the decoder?

The direct model using 12 change totals lost **5.50 balanced percentage points** going from 40 to 100 Hz and **22.32 points** in the opposite direction. This was an exploratory follow-up using existing recordings.

[Plan recorded before fitting](transfer-check-plan.md) · [Predictions](../transfer/predictions.csv) · [Counts](../transfer/results.json) · [Implementation](../brailleshift/transfer.py)

## A common input in both directions

Each original study trained on 16 letters and evaluated the same ten other letters. The [earlier comparison](replication.md) refitted all weights at each rate. Its raw models expect 612 inputs on one set and 4,200 on the other. The simpler control always takes twelve numbers, one per sensing element. Each is the sum of absolute changes between consecutive readings over a scan.

We fitted the direct and dot models once per source using those totals. We kept the source means, scales, intercepts, coefficients and thresholds when applying them to the other set. The target test does not influence the fit. No channel remapping or target calibration was applied. Each within-set control reproduces all its originally published predictions.

## Same test scans, different source of training

“Direct” here means direct regression on the **12 totals**. “Dots” uses the same totals and predicts each dot before applying XOR and AND. The first two rows of each test set use its own training letters as the comparison. Gap is balanced XOR minus this same-method comparison, in percentage points. Joint requires both answers correct.

Gaps use unrounded counts. There were no ties with the corresponding within-set fit and no constant XOR predictions.

| Train → test | Method | XOR positive recall | Negative recall | Balanced XOR | Gap | Joint | XOR yes |
|---|---|---:|---:|---:|---:|---:|---:|
| 40 → 40 | Direct | 85.17% | 58.00% | 71.58% | — | 30.45% | 1,099/2,000 |
| 40 → 40 | Dots | 63.33% | 40.07% | 51.70% | — | 33.55% | 1,219/2,000 |
| 100 → 40 | Direct | 61.67% | 36.86% | 49.26% | −22.32 | 25.30% | 1,254/2,000 |
| 100 → 40 | Dots | 45.83% | 25.79% | 35.81% | −15.89 | 22.80% | 1,314/2,000 |
| 100 → 100 | Direct | 50.67% | 92.86% | 71.76% | — | 60.30% | 202/1,000 |
| 100 → 100 | Dots | 27.00% | 71.43% | 49.21% | — | 55.70% | 281/1,000 |
| 40 → 100 | Direct | 45.67% | 86.86% | 66.26% | −5.50 | 31.80% | 229/1,000 |
| 40 → 100 | Dots | 37.00% | 33.71% | 35.36% | −13.86 | 16.60% | 575/1,000 |

Both models in both directions exceeded the five-point loss tolerance. The result closest to passing, 40 → 100 direct, lost 15 positive hits out of 300 and 42 negative hits out of 700. The two recall losses average to 5.50 points. Joint correctness fell from 603 to 318 scans. At 100 → 40 the direct model’s balanced score was slightly below the 50% constant baseline.

## One dot disappeared in each direction

The XOR totals hide a failure of the intermediate predictions. On 40 → 100, the dot-4 head returned zero on all 1,000 scans. On 100 → 40, the dot-2 head returned zero on all 2,000. In each direction XOR simply copied the other dot and AND was always zero. Direct AND was also zero throughout 40 → 40 and 40 → 100, and positive on just two scans at 100 → 40. No individual score was tied at the decision threshold. The [positive call counts](../transfer/results.json) cover all six outputs for each pair of recording sets.

These are **3,000 reused test scans**, each scored twice. Each direction still has just three positive letter designs. Changes in gain, channel layout, hardware, duration and sampling could change the totals. Physical correspondence of the channel indices is uncertain. Neither the size nor the direction of a sampling-rate effect can be inferred. The [new-session protocol](new-sessions.md) describes a separate test for previously unrecorded designs.

## Reproduce

Run `python verification/reproduce.py --with-v2` or, with the [pinned archives](../verification/README.md) on disk, run `python -m brailleshift.transfer PATH_TO_ZIP PATH_TO_PKL --check transfer`. An augmented least-squares solver with Unicode labels checks the predictions. It shares the source readers and change features. The check also compares every field and both gate compositions against the saved files. See [source credits](../NOTICE.md).
