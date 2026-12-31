# Frozen transfer between recording sets

This exploratory protocol was written before fitting the cross-set check. The original two single-set results are known. The control with the strongest balanced XOR on the two ten-letter tests motivated the representation below.

## Freeze once per source

Use the exact 40 Hz and 100 Hz alphabet scans in the [first plan](holdout-plan.md) and [second plan](replication-plan.md). For each source fit on its 16 original training letters only. For each of the 12 sensing channels take the sum of absolute first differences over the full scan. Keep the recorded channel order. Apply the original train-only normalization, mean-loss ridge penalty 0.1, unpenalized intercept and strict threshold above 0.500000000001. Fit direct XOR and AND heads and separate dot heads followed by logic.

Apply each fixed model to all ten held-out letters on both recording sets. Use no target calibration, alignment, rescaling or target-dependent threshold. Save both gates and both dot decisions on every scan. Within-set rows must reproduce every published change-total prediction. Cross-check all decisions using a separate least-squares solution.

## Readout

For each direction and method report positive and negative XOR recall, their mean, both-gates-correct rate, and the number of predicted positives. Compare each cross-set model with the same method fitted on the target set's 16 training letters, on identical test scans. Report ties and constant predictions. Treat loss of more than five balanced percentage points against this comparator as a transfer shortfall. This is a descriptive tolerance, not a statistical test.

The target alphabet contains three positive and seven negative designs. These designs were unseen by each fitted model but have been analyzed before. The two sources change multiple measurement conditions at once. The archives do not establish physical channel equivalence. They cannot replace a new acquisition with session identifiers. No claim about a cause of any difference follows from this check.
