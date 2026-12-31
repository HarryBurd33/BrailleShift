# BrailleShift changelog

## 1.2.0

- Added exploratory [matched refits](docs/matched.md) and [frozen transfer](docs/frozen-transfer.md), with per-scan decisions, fixed local plans and alternate numerical checks. Both reuse earlier recordings. The original study files and verdicts are unchanged.
- Added the 12-feature control and observed joint accuracy to the dashboard. The inspector now reports both gates and both warnings when they occur together. Tightened input audits and browser checks.
- Added an [offline decision lab](docs/decision-lab.md), a [future session schedule and scorer](docs/new-sessions.md) and an [embedded C workload and energy analyzer](native/embedded.md). Neither physical experiment has been run.
- Applied [MIT](LICENSE) to original software only. See [NOTICE](NOTICE.md) for data, reports and reuse boundaries.

## 1.1.0

- Published the [ten-letter plan](docs/holdout-plan.md) and [100 Hz replication plan](docs/replication-plan.md) before their respective test runs. Both comparisons found a reversal between ordinary and balanced XOR accuracy. Both failed the specified improvement criterion.
- Added separate dot labels, a count decoder, a quadratic fit and a within-sensor sorting control. Released every specified test decision and an [independent numerical replay](verification/README.md). The original timing hypothesis and its verdict are unchanged.
- Checked the original archive’s digital letter designs. Audited the Bristol delay fields, timing window and missing data by indentation depth without changing earlier scores.
- Added a [C11 replay](native/README.md) and measured warm throughput on one CPU. Interactive views now cover both recording sets, the class-mix sensitivity and individual failures.
- Added strict checks for corrupted tables and malformed report input, safer staged report generation, browser and accessibility tests, and cross-platform CI.

## 1.0.0 · First combined release

- Completed the [frozen iCub experiment](docs/icub.md) on 3,200 scans. Relative timing missed the primary improvement target. The full prediction table and all six dot-pair results are included.
- Added an interactive report covering the fingertip study, the earlier organoid pilot and a progressive reader for stored event counts.
- Added an exact archive audit, a separate least-squares implementation, a scan-level replay and a clock-shift sensitivity check.
- Preserved the original analysis plan at tag `icub-protocol-v1`. The prospective plan is unchanged so its checksums can be verified.

For current reproduction commands, see [README](README.md) for offline and online workflows and [NOTICE](NOTICE.md) for study-specific terms.
