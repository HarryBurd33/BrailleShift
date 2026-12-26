# BrailleShift 1.0.0

## First combined release

- Completed the [frozen iCub experiment](docs/icub.md) on 3,200 scans. Relative timing missed the primary improvement target. The full prediction table and all six dot-pair results are included.
- Added an interactive report covering the fingertip study, the earlier organoid pilot and a progressive reader for stored event counts.
- Added an exact archive audit, a separate least-squares implementation, a scan-level replay and a clock-shift sensitivity check.
- Preserved the original analysis plan at tag `icub-protocol-v1`. The prospective plan is unchanged so its checksums can be verified.

Run `python verification/reproduce.py` after installing the pinned dependency. See [README](README.md) for offline and online workflows and [NOTICE](NOTICE.md) for study-specific terms.
