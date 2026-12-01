# EEAfford Dataset Specification

## Overview

EEAfford provides aligned multi-end-effector 3D affordance masks and query-level feasibility annotations over 1,558 object instances across 40 categories.

- **Objects**: 1,558 (837 from 3D AffordanceNet + 721 from PartNet-Mobility)
- **Object–task rows**: 7,790 (`1,558 × 5` tasks)
- **Tasks (fixed order, IDs 0–4)**: `lift, open, pull, press, push`
- **End-effector channels (fixed order, 0–3)**: `gripper, suction, hook, dexterous_hand`
- **Tensor shapes**: points `[2048, 3]` (`float32`), masks `[2048, 4]` (`uint8`, binary `{0, 1}`)
- **Asset-disjoint split**:
  - `train`: 1,196 objects / 5,980 rows / 19,136 retained conditions
  - `validation`: 162 objects / 810 rows / 2,592 retained conditions
  - `final`: 200 objects / 1,000 rows / 3,200 retained conditions
  - **Total**: 1,558 objects / 7,790 rows / 24,928 retained conditions
- **Out-of-scope cells (zero supervision)**: `press × gripper`, `push × gripper`, `press × hook`, `push × hook` (6,232 records excluded from training loss, calibration, and primary metrics).
- **Provenance**: 14,575 human-reviewed/refined conditions; 10,353 object–task protocol-derived negatives; 6,816 feasible retained conditions.

## Semantics & Boundaries

- An empty mask is a valid negative annotation, not missing data. Inspect `annotation_provenance_by_executor` in each manifest row to distinguish human-reviewed negatives from protocol-derived negatives.
- Feasibility denotes target existence under the written semantic–geometric annotation protocol, not physical robot execution success.
- Do not resample or reorder point clouds independently of masks. Always verify upstream point arrays against `data/point_fingerprints.csv` using `merge_and_validate.py`.

## Minimal Loading Example

```python
import json
from pathlib import Path
import numpy as np

root = Path(".")
row = json.loads((root / "data/manifests/train.jsonl").read_text().splitlines()[0])
points = np.load(root / row["point_cloud_path"], allow_pickle=False)       # (2048, 3) float32
masks = np.load(root / row["multi_channel_mask_path"], allow_pickle=False) # (2048, 4) uint8
print(points.shape, masks.shape, row["feasibility"], row["channel_supervision"])
```
