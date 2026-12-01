# Reported EECF-Net Ensemble Protocol & Results

`eecf_ensemble_protocol.json` records the frozen three-seed ensemble configuration (`2026 / 2027 / 2028`), validation-calibrated 16-cell mask thresholds, per-end-effector feasibility thresholds, and reported final-split metrics from the paper:

- Ungated Mask IoU (U-mIoU): `61.00%`
- Predicted-Gated Mask IoU (G-mIoU): `54.40%`
- Feasibility Macro-F1: `80.10%`
- Feasibility AUPRC: `86.80%`
- False Acceptance Rate (FAR): `9.30%`
- False Rejection Rate (FRR): `13.70%`

To reproduce these numbers from the released checkpoints, run `evaluate_ensemble.py` (see root `README.md`).
