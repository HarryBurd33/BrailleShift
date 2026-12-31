# Can frozen decoders read new patterns in new sessions?

**Prospective protocol. No new robotic recordings or results yet.** The [matched refits](matched.md) reused alphabet scans and changed the training letters. This test keeps the original fits fixed and changes dots 4 and 6 independently across 16 backgrounds.

## Before the first recording

1. Using only the [100 Hz training split and settings](replication-plan.md), fit the raw dot heads, raw direct heads and direct change-total heads on 1,600 archived scans of ABCDEFGHKLMNOPQR. Check their bits against [the released predictions](../replication/predictions.csv) on the old holdout. Save the weights, training means and scales, channel map, threshold, software version and file hashes. No new session may enter training, normalization, alignment, model selection or threshold tuning.
2. Use a compatible 12-channel robotic fingertip and one six-pin cell with independently controlled pins. Record the pin geometry, height, orientation, channel order, contact force, scan path, speed, trigger and return motion. Freeze these settings and the restart and calibration procedure before testing. Use one fixed acquisition window of 350 consecutive samples at 100 Hz per contact.
3. Generate the order below and archive it with this protocol, the frozen models and a dated record of the setup before acquisition. The generator fixes seed 20261231. Do not select another order after seeing outcomes.

```sh
python verification/new_sessions.py schedule > schedule.csv
```

## Collect eight independent sessions

Start each session on a separate day. Power-cycle the robot and sensor, remount the fingertip, home the robot and repeat the fixed calibration without test labels. Log the restart, time, operator, hardware, calibration and any deviations. A partition of a continuous recording cannot serve as independent sessions.

Follow the 64 slots in order. The decimal mask is the sum of the weights of the raised dots. Dot numbers run down each column.

| Row | Left | Right |
|---|---|---|
| Top | Dot 1 weighs 1 | Dot 4 weighs 8 |
| Middle | Dot 2 weighs 2 | Dot 5 weighs 16 |
| Bottom | Dot 3 weighs 4 | Dot 6 weighs 32 |

For example, background 5 has dots 1 and 3 raised. Its four masks are 5, 13, 37 and 45 (K, M, U and X). Each session contains every mask from 0 to 63 once. Each 16-slot quarter contains every background once and each state of dots 4 and 6 four times. Each mask occurs twice in each quarter across sessions. Order within quarters is randomized.

Lift between scans. Verify the cell state independently, then save the raw trace, timestamp and checksum under an opaque scan ID. Keep the schedule and ID mapping separate from inference. Only trace values enter the models. Retain failures and audit duplicates against training and across sessions. A missing, misordered, duplicated or invalid acquisition leaves the planned test incomplete. Report the deviation and stop scoring without imputation or selective retries.

## Submit the frozen decisions

Lock the six predicted bits per scan ID before joining the schedule. Return one UTF-8 CSV in acquisition order with exactly this header and all 512 rows. Sessions and slots start at 1. Keep the generated keys unchanged and use only `0` and `1` for predictions.

```csv
session,slot,mask,raw_dot2,raw_dot4,raw_direct_xor,raw_direct_and,A_direct_xor,A_direct_and
```

```sh
python verification/new_sessions.py score predictions.csv > report.json
python -m unittest discover -s tests -p test_new_sessions.py -v
```

The [scorer](../verification/new_sessions.py) regenerates and checks every scheduled key. It derives truth from dots 2 and 4 and computes both gates from the predicted dots. It preserves impossible direct pairs and reports a secondary AND-priority rule that maps raw direct (1,1) to (0,1). All rates use a 0–1 scale. Tests use synthetic bits solely to check the software.

## Decisions fixed for this protocol

- **Primary comparison.** Score the 37 masks outside A–Z and space in each session. There are 21 XOR positives and 16 negatives. Balanced XOR averages the two class recalls. Joint accuracy requires XOR and AND both correct on a scan. The raw dot model must gain at least five balanced percentage points over the best of raw direct, change-total direct and the 50% constant, **and** achieve at least 50% joint accuracy in the same session. Require both in at least seven of eight sessions. Report all 64 masks separately, including familiar patterns. Neither that score nor the priority rule can rescue a failure.
- **Secondary sensitivity check.** On all 16 backgrounds, compare dot-4 detection among raised dot-4 scans with true dot 6 up versus down. A drop of at least ten percentage points (at least two fewer detections out of 16) in at least seven sessions meets the loss criterion. Similar sensitivities weaken this hypothesis. Report false positive rates with dot 4 down alongside sensitivity. In the new-pattern subset, only backgrounds 4, 16 and 20 have complete quartets. The subset diagnostic uses just these three to keep backgrounds identical.

These are engineering thresholds. Each decision counts eight sessions, with no scan-level significance test. The same rig and cell can carry persistent biases across restarts. The CSV alone cannot establish acquisition provenance, correct pin settings, session independence, absence of label leakage or a frozen model. Verify the logs, raw traces and model artifacts independently before interpreting a report. See [source attribution](../NOTICE.md).
