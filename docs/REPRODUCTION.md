# Reproduction Notes

## EECF-Net Entry Points

- **Training**: `python train.py --config configs/eecf_seed_<seed>.json --device cuda:0 --no-wandb` (dispatches to `implementation/training/phase1_four_prototypes/train.py`).
- **Three-seed ensemble evaluation (Paper Table 3)**: `python evaluate_ensemble.py ...` averages raw mask logits and feasibility logits across seeds `2026 / 2027 / 2028` before sigmoid, calibrates 16 retained task–EE mask thresholds on validation (`0.01..0.99`, step `0.01`, maximizing pooled mask IoU), calibrates 4 per-EE feasibility thresholds on validation (maximizing F1), and evaluates once on the final split.
- **Single-checkpoint evaluation**: `python evaluate.py ...` runs single-model diagnostic calibration (17-point default grid) and is distinct from the three-seed ensemble protocol.

## Environment & CUDA Operator

`environment.yml` and `requirements.txt` record the Python 3.11 / PyTorch 2.5.1 / CUDA 12.1 stack used for training. `external/PointNeXt` is source-only; compile `external/PointNeXt/openpoints/cpp/pointnet2_batch` against your local PyTorch/CUDA toolkit rather than copying prebuilt `.so` binaries across machines.

## Baselines

`implementation/training/openad_adapted/` and `implementation/training/laso_adapted/` contain the adapted baseline model definitions for reference. Running them requires obtaining their respective upstream repositories (OpenAD / LASO) and CLIP text features separately.
