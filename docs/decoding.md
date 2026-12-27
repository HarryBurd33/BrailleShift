# When 113 more correct answers lose the test

A two-stage model estimated two Braille dots from a tactile scan, then applied a known rule. On exploratory data it beat a direct decoder by 10.47 percentage points. On ten further letters it got more scans right overall, yet missed the [published criterion](https://github.com/HarryBurd33/BrailleShift/blob/c03707079a152668065fc70eea66c2df40ce1dcd/docs/holdout-plan.md). The direct model recognized more of the scarce positive cases. A [second recording set](replication.md) showed the same ranking reversal with different failures.

[Inspect predictions](https://harryburd33.github.io/BrailleShift/#inspect) · [Decision table](../decoding/predictions.csv) · [All metrics](../decoding/results.json) · [Code](../brailleshift/decoding.py)

## Why change the readout?

An affine ridge fit is a poor test of whether the two individual dots are detectable. On the original balanced groups, each of the four target states occurs equally often within every background. XOR is one on 10 and 01. Its covariance with either target bit is zero. The same holds for each background bit. With ideal additive dot features, the ridge solution for XOR has zero slopes and a 0.5 intercept. The tie rule predicts zero everywhere, scoring 50%.

An arbitrary affine threshold can classify three of four ideal states. It cannot separate the opposing corners perfectly. The particular squared-loss fit above is more restrictive. Our [positive control](../tests/test_decoding.py) gets 50% on ideal bits with the direct fit and 100% with three alternatives. A poor direct score alone cannot diagnose information loss in the sensor.

## What the decoder knows

The 40 Hz [source](https://doi.org/10.5281/zenodo.7050094) supplies 51 readings from each of 12 sensing elements per scan. A model sees those values or a transformation of them. The alphabet sets the targets and splits. A [static audit](../verification/audit_icub.py) checks the label order, repetition indices, numeric buffers and all 26 dot patterns against the supplied 3D designs. Space is blank and excluded. There are no exact duplicates among the 5,200 letter scans. Matching the designs cannot establish which physical plate was used for each trial.

| Model | Training targets | Inference |
|---|---|---|
| Direct | XOR and AND | Threshold each score independently. A prediction of (1,1) is impossible under the rule but retained. |
| Dot model | Dot 2 and dot 4 | Threshold each, then apply XOR and AND in software. |
| Count | Same scores as direct | Add XOR score to twice the AND score. Threshold at approximately 0.5 and 1.5 to get 0, 1 or 2. Return the corresponding valid pair. |
| Quadratic | XOR and AND | Fit direct heads after adding every degree-two product, including squares. |

The two primary models have the same affine parameter count. The dot model gets **extra supervision** because it distinguishes 01 from 10, plus the Boolean rule at inference. The count control supplies valid logic without the extra labels. Ridge scores are linear in their training targets. Since the true count equals XOR + 2 × AND, the count score equals a direct fit to count under the same settings.

All fits use training-only scaling, equal weight per letter, a free intercept and penalty 0.1 on average squared loss. A score must exceed 0.500000000001 to count as one. See the [exact settings](holdout-plan.md). For the 612 raw inputs, the quadratic design has 188,190 columns. We compute its inner products directly. With `G = X Zᵀ` for standardized rows and `H = (X²)(Z²)ᵀ`, the kernel is `G + (G² + H)/2`. Squares are elementwise. Squaring G counts cross terms twice. Adding H before halving restores each square once. The [test](../tests/test_decoding.py) compares this kernel fit to explicit products and checks that other test rows cannot change a prediction.

## From exploration to a fixed test

The initial 16 letters form a complete set of patterns over dots 2, 3, 4 and 5. We trained on three [groups](bristol.md#a-two-dot-experiment) at a time and scored the fourth. Each of 3,200 recordings received one test prediction. The original [timing hypothesis](icub.md) failed. Its counts remain unchanged.

The subsequent exploration included raw values, absolute and signed changes, timing summaries, means, short windows and endpoints, within-sensor sorting, other dot pairs, repetition-index blocks, alternative quadratic kernels, and ridge penalties 0.01, 0.1 and 1. These comparisons informed the new model choice. The 16-letter scores below are exploratory. Only the comparisons specified in the two published plans were scored on the subsequent test sets.

The new fit used all 16 letters for training. Each of the ten remaining letters contributed 200 scans. V, X and Y were the only positives. U and Z had neither target dot. I, J, S, T and W had both. Always predicting no gives **70% ordinary XOR accuracy and 50% balanced accuracy**. Always predicting (0,1) gives 50% joint accuracy. The test required a balanced XOR lead of at least five points over both the direct and constant baselines, and joint accuracy of at least 50%.

| Raw model | Positive correct | Negative correct | Ordinary XOR | Balanced XOR | Joint | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 541 / 600 | 492 / 1,400 | 51.65% | 62.65% | 43.90% | 90 |
| Dot model | 350 / 600 | 796 / 1,400 | 57.30% | 57.60% | 51.50% | 0 |

**Outcome** — The dot model passed the joint floor with 1,030 correct but fell 5.06 points behind on balanced XOR. The exact difference was −425/8,400 against a required +420/8,400. We compute gaps from counts before rounding displayed percentages.

### Every specified comparison

The first two score columns use the exploratory 16 letters. The last three use the ten test letters. A is total absolute change per sensor. AD adds centered change times. Sorted keeps 612 inputs but sorts each sensor's samples independently. It removes alignment and changes the geometry of the features. In the 16-letter training set, 131 sorted columns were constant compared with zero raw columns. A score difference cannot isolate the role of timing.

| Inputs and readout | Explore XOR | Explore joint | Test XOR | Test balanced XOR | Test joint |
|---|---:|---:|---:|---:|---:|
| A direct | 50.38% | 36.00% | 66.15% | 71.58% | 30.45% |
| A dots | 58.47% | 43.50% | 47.05% | 51.70% | 33.55% |
| AD direct | 50.78% | 38.72% | 62.75% | 71.06% | 34.85% |
| AD dots | 53.25% | 44.22% | 53.20% | 54.81% | 43.80% |
| AD count | 48.81% | 47.78% | 33.00% | 49.33% | 32.20% |
| AD quadratic | 50.25% | 37.41% | 60.90% | 68.31% | 37.20% |
| Sorted direct | 50.59% | 39.62% | 62.70% | 44.79% | 36.05% |
| Sorted dots | 55.16% | 53.16% | 55.40% | 42.90% | 38.30% |
| Raw direct | 53.97% | 43.59% | 51.65% | 62.65% | 43.90% |
| Raw dots | 64.44% | 58.84% | 57.30% | 57.60% | 51.50% |
| Raw count | 54.81% | 52.50% | 54.40% | 49.86% | 47.30% |
| Raw quadratic | 57.69% | 40.25% | 64.45% | 67.08% | 50.55% |

A direct had the highest balanced XOR and never predicted a positive AND on these test letters. Raw quadratic and A direct each beat raw dots on **both** XOR class recalls. The primary comparison asked which way of decoding the same raw scan worked better. Its two models were never the only choices.

## What changed the ranking?

The dot model corrected 493 XOR errors and introduced 380. The net gain was 113. It gained 304 negatives and lost 191 positives. Balanced accuracy gives each positive 7/3 as much weight as a negative.

For a positive share `p`, keep the observed mix of letters within each class. The change in ordinary accuracy is

```text
Δ(p) = (1 − p) × 304/1400 − p × 191/600
```

At the observed share 0.30 the gap is +5.65 points. At 0.50 it is −5.06. The two models tie at exactly `p = 912/2249`, about 40.55%. Even there, always predicting no scores 59.45% against their 57.46%. Below the crossing that constant beats the dot model. Above it direct does. This is a sensitivity calculation with **fixed conditional recalls**, not a forecast for a different reader.

**V exposes a second trap.** The dot model got 18 of 200 XOR decisions right on V. It recovered both dots correctly just four times. In 14 more cases it swapped them, so XOR and AND both looked right. Across all ten letters, 130 double mistakes preserved XOR. A correct gate answer need not imply correct dot detection.

Removing V from the saved results, without refitting, changes the balanced gap to +7.61 points. No other single omission reverses it. This post hoc diagnostic also removes the only dot-2-only test letter. See the [ten omission scores](../decoding/results.json) and [second sensor](replication.md) before generalizing.

## What the comparison leaves open

All training letters have dot 1 and lack dot 6. Every test letter changes at least one of those conditions. Among the ten test letters, absence of dot 1 predicts AND perfectly. Removing letter metadata cannot remove such correlations from a physical signal. The [source study, §2.1](https://doi.org/10.3389/fnins.2022.951164) varied starting positions under controlled travel and speed. These recordings cannot establish generalization to new speeds, users, or biological systems.

Repeated scans are clustered by letter. Three positive letters do not support a precise estimate of population performance. We provide per-letter evidence and paired sensitivity in place of a trial-level significance claim. The [independent implementation](../verification/independent_decoding.py) checks all 166,400 prediction bits using the same pinned loader and a separate fit. [Reproduce](../README.md#reproduce-the-results) · [Prior art](related.md) · [Data terms](../NOTICE.md).
