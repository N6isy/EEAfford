# EEAfford: A Benchmark for Multi-End-Effector 3D Affordance Grounding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset on HuggingFace](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/liuzhuoqing/EEAfford-Dataset)
[![Weights on HuggingFace](https://img.shields.io/badge/HuggingFace-Checkpoints-orange)](https://huggingface.co/liuzhuoqing/EEAfford-EECF-Net)
[![Venue](https://img.shields.io/badge/Venue-AAAI--27-red)]()

Official code, benchmark metadata, and evaluation suite for **EEAfford: A Benchmark for Multi-End-Effector 3D Affordance Grounding** (AAAI 2027).

> **Authors**: Zeqi Liu, Rongjiang Zhu, Junyu Chen, Shuo Yang, Xinxiao Wu  
> **Affiliation**: Beijing Institute of Technology

---

## Overview

Given a 3D object point cloud `P ∈ R^{2048×3}` and a manipulation task `t ∈ {lift, open, pull, press, push}`, **multi-end-effector 3D affordance grounding** predicts, for each of four end-effector families in fixed channel order `[gripper, suction, hook, dexterous_hand]`:
1. **Feasibility**: whether a protocol-valid target region exists for that end effector on the object–task pair;
2. **Point-level Affordance Mask**: which points on the object are compatible with that end effector.

This repository hosts the lightweight **code, configurations, manifests, and source-reconstruction/verification tools**. Large binary artifacts are hosted separately:
- **Aligned Masks & Manifests Package**: [HuggingFace Dataset](https://huggingface.co/datasets/liuzhuoqing/EEAfford-Dataset) (author-created annotations only; **no upstream geometry redistributed**)
- **Pretrained EECF-Net Checkpoints (3 seeds, 36 MB total)**: [HuggingFace Models](https://huggingface.co/liuzhuoqing/EEAfford-EECF-Net)

---

## Repository Structure

```text
EEAfford/
├── LICENSE                         # MIT License (code)
├── THIRD_PARTY_NOTICES.md          # Upstream dataset terms & PointNeXt MIT notice
├── MASK_RELEASE_NOTICE.md          # Data release boundary
├── environment.yml                 # Conda environment (Python 3.11 / PyTorch 2.5.1 / CUDA 12.1)
├── requirements.txt                # Complete Python dependencies
├── train.py                        # EECF-Net training entry point
├── evaluate.py                     # Single-checkpoint diagnostic evaluator
├── evaluate_ensemble.py            # Three-seed logit-ensemble calibration & evaluation CLI
├── merge_and_validate.py           # Verify user-supplied upstream points & materialize manifests
├── configs/                        # EECF-Net configs for seeds 2026 / 2027 / 2028
├── implementation/                 # EECF-Net & adapted baseline implementations
├── external/PointNeXt/             # PointNeXt/OpenPoints backbone source (MIT License retained)
├── rebuild/                        # Upstream PartNet-Mobility point conversion utilities
├── data/                           # Lightweight frozen manifests, fingerprints, source mappings
├── results/                        # Frozen ensemble thresholds & reported benchmark numbers
├── scripts/                        # Convenience shell launchers
└── docs/                           # Detailed dataset & reproduction notes
```

---

## Installation

```bash
conda env create -f environment.yml
conda activate eeafford-submission

# Compile PointNet++ CUDA operators for your local PyTorch/CUDA toolkit
(cd external/PointNeXt/openpoints/cpp/pointnet2_batch && python -m pip install --no-build-isolation .)
```

> A compatible CUDA toolkit and C++ compiler (`ninja`, `g++`) are required to build `pointnet2_batch`.

---

## Data Preparation (Source-License-Aware)

To respect the licenses of upstream 3D asset sources, **no upstream meshes or point clouds are redistributed**.

1. **Download author-created aligned masks & manifests** from [HuggingFace Dataset](https://huggingface.co/datasets/liuzhuoqing/EEAfford-Dataset) and extract into the repository root:
   ```bash
   sha256sum -c EEAfford_aligned_masks_and_manifests.tar.gz.sha256
   tar -xzf EEAfford_aligned_masks_and_manifests.tar.gz -C .
   ```
2. **Obtain upstream 3D assets independently** under their official terms:
   - [3D AffordanceNet](https://github.com/Gorilla-Lab-SCUT/AffordanceNet) (837 objects)
   - [PartNet-Mobility / SAPIEN](https://sapien.ucsd.edu/downloads) (721 objects; conversion helper in `rebuild/convert_partnet_mobility.py`)
3. **Verify exact point-order SHA-256 fingerprints and materialize manifests**:
   ```bash
   python merge_and_validate.py \
     --upstream-points /path/to/upstream_points \
     --output data/materialized_manifests
   ```
   Alternatively, place the verified arrays directly under `upstream_points/3d_affordancenet/` and `upstream_points/partnet_mobility/` so the default relative paths in `data/manifests/*.jsonl` resolve directly.

### Benchmark Summary

| Split | Objects | Object–Task Rows | Retained In-Scope Conditions |
|---|---:|---:|---:|
| Train | 1,196 | 5,980 | 19,136 |
| Validation | 162 | 810 | 2,592 |
| Final Evaluation | 200 | 1,000 | 3,200 |
| **Total** | **1,558** | **7,790** | **24,928** |

- **40 categories**, **5 tasks** (`lift, open, pull, press, push`), **4 end-effector families** (`gripper, suction, hook, dexterous_hand`).
- The 4 structural out-of-scope cells (`press/push × gripper/hook`) have zero supervision and are excluded from primary metrics.
- **Provenance**: 14,575 human-reviewed/refined conditions + 10,353 object–task protocol-derived negatives (6,816 feasible retained conditions). Empty masks are valid annotations; feasibility reflects protocol compatibility, not physical robot execution success. See [docs/DATASET.md](docs/DATASET.md).

---

## Pretrained Checkpoints & Evaluation

Download the three EECF-Net checkpoints (`eecf_seed_2026.pt`, `eecf_seed_2027.pt`, `eecf_seed_2028.pt`) from [HuggingFace Models](https://huggingface.co/liuzhuoqing/EEAfford-EECF-Net) into `checkpoints/` and verify checksums:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

### 1. Three-Seed Ensemble Evaluation (Paper Table 3 Protocol)

```bash
sh scripts/evaluate_ensemble.sh cuda:0
```

Or run directly with custom manifests (e.g., materialized manifests) or frozen thresholds (`--thresholds-json results/eecf_ensemble_protocol.json`):

```bash
python evaluate_ensemble.py \
  --configs configs/eecf_seed_2026.json configs/eecf_seed_2027.json configs/eecf_seed_2028.json \
  --checkpoints checkpoints/eecf_seed_2026.pt checkpoints/eecf_seed_2027.pt checkpoints/eecf_seed_2028.pt \
  --output-json runs/eecf_ensemble/evaluation.json \
  --device cuda:0
```

**Reported EECF-Net Three-Seed Ensemble Results (Final Held-Out Split, In-Scope-16):**

| Method | U-mIoU ↑ | G-mIoU ↑ | Feas. F1 ↑ | AUPRC ↑ | FAR ↓ | FRR ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **EECF-Net (3-seed ensemble)** | **61.0%** | **54.4%** | **80.1%** | **86.8%** | **9.3%** | **13.7%** |

### 2. Single-Checkpoint Diagnostic Evaluation

```bash
sh scripts/evaluate_single_seed.sh 2026 cuda:0
```

> Note: Single-checkpoint evaluation uses single-seed validation calibration and produces single-model diagnostics (~58.2% mean U-mIoU), not the three-seed ensemble numbers above. See [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

---

## Training from Scratch

```bash
# Train a single seed (100 epochs, batch size 16, 2048 XYZ points)
python train.py --config configs/eecf_seed_2026.json --device cuda:0 --no-wandb

# Or train all three seeds sequentially
sh scripts/train_three_seeds.sh cuda:0
```

---

## Citation

If you find EEAfford useful in your research, please cite our paper as well as the upstream datasets (3D AffordanceNet, PartNet, PartNet-Mobility, SAPIEN) and PointNeXt:

```bibtex
@inproceedings{eeafford2027,
  title     = {EEAfford: A Benchmark for Multi-End-Effector 3D Affordance Grounding},
  author    = {Liu, Zeqi and Zhu, Rongjiang and Chen, Junyu and Yang, Shuo and Wu, Xinxiao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License & Acknowledgments

- Original code is licensed under the [MIT License](LICENSE).
- PointNeXt/OpenPoints backbone code in `external/PointNeXt/` retains its original MIT License.
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [MASK_RELEASE_NOTICE.md](MASK_RELEASE_NOTICE.md) for upstream dataset terms.
