# Which decoder would you choose?

Start with a blank Python file and the [40 Hz predictions](../decoding/predictions.csv). A scan has two answers, always written in **(XOR, AND)** order. XOR asks whether exactly one of dots 2 and 4 is raised. AND asks whether both are raised.

## Try the recount before seeing the scores

1. Use `csv.DictReader` without importing project code. Keep only `split == "holdout"`. Check that you have 2,000 distinct `(letter, repetition)` pairs. Convert the bits to integers. In Python even the string `"0"` is truthy.
2. Compare `raw_direct_xor` with `xor_target`. Count true positives (TP), true negatives (TN), misses (FN) and false alarms (FP). Separately count scans where XOR **and** `raw_direct_and` match their respective targets. Call that count JOINT.
3. Calculate ordinary accuracy `(TP + TN) / N`, balanced accuracy `(TP / (TP + FN) + TN / (TN + FP)) / 2` and joint accuracy `JOINT / N`. What would always saying zero score on the two XOR measures?

After [installing NumPy](../README.md#reproduce-the-results), run this from the repository root. Replace each uppercase argument with your integer count. The checker names only the fields to revisit.

```sh
python verification/decision_lab.py --check TP TN FN FP JOINT
```

## Change the decision

- Repeat for `raw_dots` (predict dots, then apply logic) and `A_direct` (predict both answers from 12 sensor change totals). Which of the three minimizes `3 × FN + FP`? Which maximizes joint accuracy? Try the [100 Hz holdout](../replication/predictions.csv) separately.
- Inspect V, repetition 1 at 40 Hz. Compare `dot2` and `dot4` with `raw_dot2` and `raw_dot4`. Can two wrong dots give two right answers?
- The true pair can never be (1,1), but the direct model can predict it. On those rows alone, try (0,1) for AND priority and (1,0) for XOR priority. Predict the change in joint hits by counting **true pairs** among conflicts. Repeat on the 40 Hz exploratory rows (`split == "cube"`).

Reveal all three tables with the [offline checker](../verification/decision_lab.py). The second run makes misses and false alarms equally costly. Both runs validate the bundled predictions without refitting models or changing any files.

```sh
python verification/decision_lab.py
python verification/decision_lab.py --miss-cost 1
```

<details>
<summary>Worked answers and a check on the reasoning</summary>

Here is one way to count the decisions without the project scoring functions.

```python
import csv
from collections import Counter

with open("decoding/predictions.csv", newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "holdout"]
assert len(rows) == len({(r["letter"], r["repetition"]) for r in rows}) == 2000
counts = Counter()
joint = 0
for row in rows:
    truth = (int(row["xor_target"]), int(row["and_target"]))
    guess = (int(row["raw_direct_xor"]), int(row["raw_direct_and"]))
    counts[truth[0], guess[0]] += 1
    joint += guess == truth
print(counts[1, 1], counts[0, 0], counts[1, 0], counts[0, 1], joint)
```

At 40 Hz the direct counts are **541, 492, 59, 908 and 878** in checker order. This gives 51.65% ordinary, 62.65% balanced and 43.90% joint. Only V, X and Y are XOR positive. Always saying zero gets 1,400 of 2,000 right (70%) and captures none of the positives (50% balanced).

The dot model gains 304 true negatives and loses 191 true positives. That adds 113 correct scans. Equal class weighting gives a change of `(304/1400 − 191/600) / 2`, or **−5.06 percentage points** before rounding the two scores.

| Holdout | Direct cost | Dots cost | Change totals cost | Highest joint accuracy |
|---|---:|---:|---:|---|
| 40 Hz | 1,085 | 1,354 | 855 | Dots, 51.50% |
| 100 Hz | 453 | 686 | 494 | Dots, 69.80% |

At three units per miss, change totals cost least at 40 Hz and raw direct costs least at 100 Hz among these three. With equal costs, change totals win both. These are illustrative choices. The [original test](decoding.md) used balanced XOR and a joint accuracy threshold.

V has dots (1,0). Reversing them to (0,1) still yields (1,0) for the two gates. The raw dot model swapped both dots on **14 of its 18 joint hits** on V at 40 Hz.

| Original rows | Direct conflicts | Extra joint hits with AND priority | Extra joint hits with XOR priority | Neither fixes both gates |
|---|---:|---:|---:|---:|
| 40 Hz exploratory | 244 | 131 | 108 | 5 |
| 40 Hz holdout | 90 | 90 | 0 | 0 |
| 100 Hz holdout | 120 | 120 | 0 | 0 |

XOR priority preserves every XOR answer. AND priority flips XOR to zero. In exploration it corrects 136 XOR errors and creates 108 new ones. Even with 28 more correct, cost rises by `3 × 108 − 136 = 188`.

The holdouts suggested AND priority after the answers were known. On [changed training and test groups](matched.md), it lost 49 correct XOR answers in one 40 Hz block and gained 23 in another. Those refits reuse the recordings. To test a policy independently, fix the rule and costs in advance and reserve new recording sessions.

</details>

[Data sources and terms](../NOTICE.md)
