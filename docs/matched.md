# What changes when different letters train the decoder?

**At 100 Hz, the dot model found dot 4 on 199 of 200 X and Y scans after refitting.** The [earlier model](replication.md) found it on [2 of the same 200 scans](../replication/predictions.csv). A second finding also depended on which letters were held out. Giving AND priority when a direct prediction was impossible helped on groups with all four input states and hurt XOR accuracy on groups with dot 2 always down.

[Plan recorded before these refits](matched-plan.md) · [All 4,800 decisions](../matched/predictions.csv) · [Counts and rates](../matched/results.json) · [Code](../brailleshift/matched.py)

These are **exploratory** results. Earlier errors on these recordings motivated both questions. The new fits reuse the two archives and leave the original [40 Hz](decoding.md) and [100 Hz](replication.md) verdicts unchanged.

## Does the model miss dot 4 more often when dot 6 is raised?

We held out each row of this table in a separate fit. Read across to see the two dots change while the other four stay fixed. Each column heading gives the true state of **(dot 4, dot 6)**. Dot 2 is down in every cell.

| Raised background dots | (0,0) | (1,0) | (0,1) | (1,1) |
|---|---|---|---|---|
| 1, 3 | K | M | U | X |
| 1, 3, 5 | O | N | Z | Y |

Sensitivity counts detections among scans with dot 4 raised. For example, the first row below compares M with X. The false positive rate counts detections when dot 4 is down, comparing K with U. The gap is sensitivity with dot 6 up minus sensitivity with it down, in percentage points.

| Set | Family | Sensitivity, 6 down | Sensitivity, 6 up | Gap | False positives, 6 down | False positives, 6 up |
|---|---|---:|---:|---:|---:|---:|
| 40 Hz | KMUX | 197/200 (98.5%) | 179/200 (89.5%) | −9 | 144/200 (72%) | 112/200 (56%) |
| 40 Hz | ONZY | 188/200 (94%) | 172/200 (86%) | −8 | 37/200 (18.5%) | 62/200 (31%) |
| 40 Hz | Both | 385/400 (96.25%) | 351/400 (87.75%) | −8.5 | 181/400 (45.25%) | 174/400 (43.5%) |
| 100 Hz | KMUX | 100/100 (100%) | 99/100 (99%) | −1 | 0/100 (0%) | 14/100 (14%) |
| 100 Hz | ONZY | 100/100 (100%) | 100/100 (100%) | 0 | 91/100 (91%) | 1/100 (1%) |
| 100 Hz | Both | 200/200 (100%) | 199/200 (99.5%) | −0.5 | 91/200 (45.5%) | 15/200 (7.5%) |

**The proposed direction did not hold in every comparison.** Sensitivity fell in both 40 Hz families. At 100 Hz the difference was one scan in KMUX and a tie in ONZY. Near-perfect sensitivity also hid 91 false alarms on O alone. The false alarm rate moved in opposite directions across the two backgrounds at each frequency.

The earlier model trained on 16 letters, all with dot 6 down. Each new model trained on 22 letters, including four with dot 6 up. The X fit could learn from Y and W, and the Y fit from X and W. Each also lost two earlier training letters. More training data, different letter identities and exposure to dot 6 changed together. This comparison cannot identify which change helped. W has dot 2 raised and falls outside this matched test.

## Which answer should survive an impossible pair?

A raw direct model sometimes predicts both XOR and AND as one. For these conflicts alone, AND priority gives (0,1) and XOR priority gives (1,0). The following counts show which answer was actually correct on those scans. When neither was true, neither policy could recover the joint answer.

| Set | Block | Conflicts | Neither true | XOR true | AND true |
|---|---|---:|---:|---:|---:|
| 40 Hz | Matched | 55 | 3 | 52 | 0 |
| 100 Hz | Matched | 1 | 0 | 1 | 0 |
| 40 Hz | Balanced | 105 | 0 | 41 | 64 |
| 100 Hz | Balanced | 97 | 0 | 36 | 61 |

In the 40 Hz matched block, AND priority corrected three XOR errors but spoiled 52 correct answers, a loss of 49. In the 40 Hz balanced block it corrected 64 and spoiled 41, a gain of 23. The 100 Hz changes were −1 and +25. XOR priority preserves every XOR decision. It rescues a joint answer exactly when XOR was true in a conflict.

### Accuracy on each block

Each block pools two separate fits per recording set, giving **1,600 scans at 40 Hz and 800 at 100 Hz**. Each has equal numbers of positive and negative XOR targets, so the XOR column reports **both ordinary and balanced accuracy**. Joint means both gates correct on a scan. Invalid counts the remaining (1,1) pairs. The change totals model predicts gates directly from 12 absolute-change sums. Priority rules apply only to raw direct.

**Matched groups KMUX and ONZY** have no AND positives. AND sensitivity is undefined.

| Model | 40 Hz XOR | 40 Hz joint | Invalid | 100 Hz XOR | 100 Hz joint | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Raw direct | 774 (48.38%) | 546 (34.13%) | 55 | 410 (51.25%) | 255 (31.88%) | 1 |
| AND priority | 725 (45.31%) | 546 (34.13%) | 0 | 409 (51.13%) | 255 (31.88%) | 0 |
| XOR priority | 774 (48.38%) | 598 (37.38%) | 0 | 410 (51.25%) | 256 (32.00%) | 0 |
| Raw dots | 771 (48.19%) | 538 (33.63%) | 0 | 718 (89.75%) | 685 (85.63%) | 0 |
| Change totals | 860 (53.75%) | 594 (37.13%) | 2 | 495 (61.88%) | 435 (54.38%) | 0 |

**Balanced groups ABCF and EHDG** each include all four states of dots 2 and 4. Dot 6 stays down. Raw dots gave the most joint hits on each recording set here.

| Model | 40 Hz XOR | 40 Hz joint | Invalid | 100 Hz XOR | 100 Hz joint | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Raw direct | 860 (53.75%) | 662 (41.38%) | 105 | 612 (76.50%) | 576 (72.00%) | 97 |
| AND priority | 883 (55.19%) | 726 (45.38%) | 0 | 637 (79.63%) | 637 (79.63%) | 0 |
| XOR priority | 860 (53.75%) | 703 (43.94%) | 0 | 612 (76.50%) | 612 (76.50%) | 0 |
| Raw dots | 972 (60.75%) | 928 (58.00%) | 0 | 732 (91.50%) | 732 (91.50%) | 0 |
| Change totals | 830 (51.88%) | 508 (31.75%) | 4 | 571 (71.38%) | 441 (55.13%) | 54 |

## What the split protects

Every fit excluded all repetitions of its four test letters from training and scaling. Only tactile values entered the predictors. The hash-checked archive readers excluded Space. We found zero duplicate alphabet scans within either archive and zero identical traces crossing any of the eight train/test boundaries. Each fit used 4,400 training scans at 40 Hz or 2,200 at 100 Hz.

There is still a risk of selection bias because the questions came from prior scores. The training sets overlap, test letters enter other fits, and each matched cell represents just one letter per background. We cannot rule out cues from acquisition order or recording sessions. No per-scan significance test or policy selection follows. A stronger test would vary dots 4 and 6 independently on more backgrounds, balance acquisition order, hold out entire new sessions and specify a meaningful effect size before collection.

## Reproduce and check

From the repository root with [dependencies installed](../requirements.txt), supply the two pinned files from [the data instructions](../verification/README.md). The first command creates a separate copy. The second compares all three published files without overwriting them.

```sh
python -m brailleshift.matched data/reading_braille_data.zip data/data_braille_letters_0.0.pkl --out results/matched
python -m brailleshift.matched data/reading_braille_data.zip data/data_braille_letters_0.0.pkl --check matched
python -m unittest discover -s tests -p test_matched.py -v
```

The check also recomputes all 57,600 output bits, including the derived decisions, with Unicode Braille targets and alternate numerical solvers. It uses [augmented least squares](../verification/independent_decoding.py) for narrow inputs and [dual ridge](../verification/independent_v2.py) for wide 100 Hz raw scans. The solvers share the archive readers and split masks. Agreement checks the calculations and provides no additional recording evidence.

The [new-session protocol](new-sessions.md) describes how to test these rules on fresh recordings, including patterns outside the alphabet.

The two tactile datasets are by Simon F. Müller-Cleve and Istituto Italiano di Tecnologia, CC BY 4.0. See [source terms and changes](../matched/NOTICE.txt) and [project attribution](../NOTICE.md).
