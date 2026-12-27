# Repeat the ten-letter test at 100 Hz

**Decision record before scoring the second archive.** The [40 Hz plan](holdout-plan.md) predicted that estimating dots, then applying a known Boolean rule, would outperform direct regression. The 40 Hz candidate got more XOR answers right in total but lost on balanced accuracy. It met the joint-accuracy floor only. Here we ask whether the same model comparison passes on another recording set and whether the ranking reversal recurs. The first study informed this choice. It is a public, prospective specification for the second archive, without a sealed test server.

## One recording file

Use [Müller-Cleve and IIT, Tactile Braille Letters Dataset V2.1](https://doi.org/10.5281/zenodo.13841759), CC BY 4.0. The record describes improved fingertip sensors and 100 Hz sampling. Use the first listed sample file, `data_braille_letters_0.0.pkl`, only. No other variant or event encoding counts as additional trials. We make no physical interpretation of the filename suffix.

- Size 166,782,788 bytes. Published MD5 `b8b97199ded29535f3a8b573f09adb44`. SHA-256 `7d87b845eec7fb141453a7500afc686866818f28ce856ee1fde4cd5521661d20`.
- Before this decision we inspected the release description, hashes, serialized schema, dimensions, repetition vector and label order. No model outcomes from this file were used. Validate the numeric buffers statically without executing the serialized object.
- The archive has 100 repetitions per label, starting with Space, then A–Z. Exclude Space. Use only the 350 × 12 taxel array in stored order. Do not use perturbations, timestamps, robot states, letter names or repetition indices as predictors. Verify shape, finiteness, key coverage, disjoint letters and exact duplicate counts. Stop on a schema mismatch. Report duplicates and retain all trials.

## Frozen comparison

Train on 1,600 recordings of ABCDEFGHKLMNOPQR and test on all 1,000 recordings of IJSTUVWXYZ. Start from fresh parameters on this dataset. No weights or calibration statistics transfer across sensors. No cropping, pooling, resampling or time alignment in the primary comparison. Flatten in time-major order, 4,200 features. Use train-only means and population standard deviations, replacing scales below 1e−10 by 1. Fit a free intercept and minimize average squared loss with ridge penalty 0.1. Letter counts are equal. Classify a score as one only above 0.500000000001.

- The candidate estimates dots 2 and 4 separately, thresholds them, then computes XOR and AND.
- The comparator estimates XOR and AND directly with two independent heads. Preserve any invalid (1,1) decisions.
- As a secondary check, repeat both fits on 12 absolute-change totals, summing the absolute successive differences for each channel. These results cannot replace the primary models.

Use the same [alphabet mapping](../brailleshift/model.py) and relative criteria as the first test. There are 300 XOR positives and 700 negatives. Balanced XOR is the mean of the two class recalls, exactly `(7 × TP + 3 × TN) / 4200`. A pass requires **both** a gain of at least 210 numerator units over the greater of the raw direct model and 2,100 (the constant), and at least 500 correct joint predictions out of 1,000. Do not change the test based on the new outcomes.

## Replication questions

Report both class recalls, ordinary and balanced XOR, correct joint and invalid counts, paired changes, per-letter outcomes, dot mistakes and every test decision. Record whether the sign reversal from 40 Hz recurs. Require strictly more ordinary correct XOR decisions for the raw dot model and strictly lower balanced XOR. A tie does not qualify. Also report the two models’ correct XOR counts for V, the only positive with dot 2 alone. These diagnostics do not change the pass criteria.

Changing the sensor, sampling frequency, recorded duration, model width and number of observations together prevents attributing a difference to any single change. Letter combinations and possible setup-specific cues still limit inference. This is a replication of a procedure within another recording set, not a test of deploying the same fitted model on new hardware.
