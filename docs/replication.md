# The ranking reversed again on a second fingertip recording set

**The direction replicated. The dot model failed the improvement criterion again.** On 1,000 test scans it answered 141 more XOR questions correctly than direct regression. Its balanced accuracy was 7.74 percentage points lower. The errors moved from V to X and Y.

[Plan published before fitting](https://github.com/HarryBurd33/BrailleShift/blob/83508df2d9447791795a44956818e0f8b6287615/docs/replication-plan.md) · [Test decisions](../replication/predictions.csv) · [Counts](../replication/results.json) · [40 Hz comparison](decoding.md)

## What changed

The [V2.1 data record](https://doi.org/10.5281/zenodo.13841759) describes upgraded sensors and 100 Hz sampling. We used just `data_braille_letters_0.0.pkl`. The release does not explain the suffix in enough detail to interpret it here. We did not count threshold encodings of a scan as independent records.

| | First set | Replication |
|---|---:|---:|
| Readings × sensors | 51 × 12 | 350 × 12 |
| Repetitions per letter | 200 | 100 |
| Training scans on 16 letters | 3,200 | 1,600 |
| Test scans on ten letters | 2,000 | 1,000 |
| XOR positives | 600 | 300 |

Both used ABCDEFGHKLMNOPQR for training and IJSTUVWXYZ for the ten-letter test. Space was excluded. In each study the two raw models received the same sensor array. Directly supervised XOR and AND heads competed against two dot heads followed by software logic. We refitted every parameter on the second training set, using the same standardization, ridge penalty and threshold. The [full specification](replication-plan.md) includes the file hashes and decision criteria.

## Frozen decisions

| Model | Positive correct | Negative correct | Ordinary XOR | Balanced XOR | Joint | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Raw direct | 285 / 300 | 292 / 700 | 57.70% | 68.36% | 56.70% | 120 |
| Raw dots | 98 / 300 | 620 / 700 | 71.80% | 60.62% | 69.80% | 0 |
| Amount direct | 152 / 300 | 650 / 700 | 80.20% | 71.76% | 60.30% | 5 |
| Amount dots | 81 / 300 | 500 / 700 | 58.10% | 49.21% | 55.70% | 0 |
| Constant (0,1) | 0 / 300 | 700 / 700 | 70.00% | 50.00% | 50.00% | 0 |

- **Balanced accuracy failed.** The candidate needed 210 more numerator units than the stronger of raw direct and the constant. It got 2,546 versus 2,871 out of 4,200, a deficit of 325.
- **Joint accuracy passed.** Both outputs were correct on 698 scans, clearing the 500-scan floor.
- **The reversal recurred.** The dot model corrected 338 XOR errors and introduced 197. It gained 328 correct negatives and lost 187 positives. Positive recall fell from 95.00% to 32.67%. Negative recall rose from 41.71% to 88.57%.

The 12-input amount control sums absolute successive changes per sensing element. Direct regression on this summary gave the highest balanced XOR score in both studies. It scored just 30.45% joint at 40 Hz. Deciding between the models requires specifying which errors matter. The secondary comparisons did not change the primary decision.

## The failures moved

Each cell below counts correct XOR decisions. The first recording set has twice as many scans per letter as the second. Compare within a recording set or convert to rates.

| Letter | Dots 2,4 | 40 Hz direct / 200 | 40 Hz dots / 200 | 100 Hz direct / 100 | 100 Hz dots / 100 |
|---|---|---:|---:|---:|---:|
| I | 11 | 123 | 150 | 99 | 100 |
| J | 11 | 110 | 128 | 100 | 100 |
| S | 11 | 127 | 151 | 74 | 100 |
| T | 11 | 33 | 53 | 2 | 100 |
| U | 00 | 39 | 122 | 0 | 100 |
| V | 10 | 183 | 18 | 100 | 96 |
| W | 11 | 38 | 52 | 10 | 20 |
| X | 01 | 187 | 166 | 100 | 2 |
| Y | 01 | 171 | 166 | 85 | 0 |
| Z | 00 | 22 | 140 | 7 | 100 |

At 100 Hz, the dot model got both target dots right on 698 scans, only dot 2 wrong on four, only dot 4 wrong on 278, and both wrong on 20. The 20 double errors were all on W. They preserved XOR but changed AND. The 298 errors involving dot 4 were on W (100), X (98) and Y (100).

**Exploratory observation.** W, X and Y are the only test letters with dots 4 and 6 both raised. No training letter has dot 6. That pattern suggests a specific missing condition to test, but an association involving three letter designs cannot identify a cause. A useful new data collection would independently vary dots 4 and 6 while matching other raised dots and recording conditions.

**Sensitivity to one letter.** Keeping each class's mix of letters fixed, the raw models tie at a positive share of 984/2,293 (42.91%). In a separate exploratory check, leaving out X without refitting gives the dot model a 1.18-point balanced lead. No other single omission flips the sign here. On the first set, only omitting V did. Both original decisions use every letter. The [results file](../replication/results.json) includes all ten omissions.

This is evidence about two training procedures and two public recording sets. The recording length, hardware, repetition count, sample rate and number of fitted weights changed together. The experiment does not isolate any one change or evaluate frozen weights on a different sensor. The same three letters are positives in both tests. The 3,000 test scans do not constitute 3,000 independent letter designs.

## Follow-up

The [matched letter study](matched.md) tested the dot-6 observation under new training splits. The [frozen transfer check](frozen-transfer.md) applied the 12-feature models from each set to the other without refitting. Both analyses reuse the two archives.

## Verification

From the repository root, after the [quick start](../README.md#reproduce-the-results), run `python verification/reproduce.py --with-v2`. The [V2.1 loader](../extensions/icub_v2.py) checks file size and SHA-256 before interpreting static descriptors and numeric buffers. No pickle objects execute. No robot-state, perturbation or timestamp channels enter the models. All 2,600 alphabet scans were finite and distinct. Every train and test key was present exactly once.

The main implementation [fits in feature space](../brailleshift/replication.py). A [second implementation](../verification/independent_v2.py) uses Unicode Braille targets and solves in trial space. It checks all 20,000 cells, including 12,000 predicted bits. Both use the same archive reader. See [attribution](../NOTICE.md) for the CC BY 4.0 source.
