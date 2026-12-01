#!/usr/bin/env python3
"""Evaluate the three-seed EECF-Net logit ensemble on EEAfford (In-scope-16).

This CLI reproduces the paper's ensemble protocol:
1. Average raw mask logits and feasibility logits across the three frozen seeds
   (2026, 2027, 2028) before applying sigmoid and thresholding.
2. Calibrate 16 task-end-effector mask thresholds on validation using the
   99-point grid (0.01..0.99, step 0.01) maximizing pooled mask IoU.
3. Calibrate 4 per-end-effector feasibility thresholds on validation maximizing
   binary F1.
4. Apply the frozen validation thresholds once to the final evaluation split.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "implementation"))

from training.constants import EXECUTORS, TASKS  # noqa: E402
from training.phase1_four_prototypes.model import build_phase1_model  # noqa: E402
from training.train import load_config, make_loader, resolve, seed_everything  # noqa: E402

OOS_PAIRS = {
    ("press", "gripper"),
    ("push", "gripper"),
    ("press", "hook"),
    ("push", "hook"),
}
MASK_GRID = np.linspace(0.01, 0.99, 99, dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/eecf_seed_2026.json",
            "configs/eecf_seed_2027.json",
            "configs/eecf_seed_2028.json",
        ],
        help="Model config JSON paths (1 shared config or 1 per checkpoint).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Checkpoint .pt paths for the ensemble (e.g., 3 seed checkpoints).",
    )
    parser.add_argument("--dataset-root", default=".", help="Project/dataset root.")
    parser.add_argument("--val-manifest", default="", help="Override validation manifest.")
    parser.add_argument("--test-manifest", default="", help="Override final evaluation manifest.")
    parser.add_argument(
        "--thresholds-json",
        default="",
        help="Optional pre-calibrated protocol JSON (e.g. results/eecf_ensemble_protocol.json) "
        "to reuse frozen thresholds instead of recalibrating on validation.",
    )
    parser.add_argument(
        "--output-json",
        default="runs/eecf_ensemble/evaluation.json",
        help="Path to write summary metrics and calibrated thresholds.",
    )
    parser.add_argument("--device", default="", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-eval-seed", type=int, default=27072800)
    parser.add_argument("--test-eval-seed", type=int, default=27072900)
    return parser.parse_args()


def load_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_phase1_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model


def sigmoid_numpy(values: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(values).detach().cpu().numpy().astype(np.float32)


def collect_ensemble(
    config: dict[str, Any],
    models: list[torch.nn.Module],
    *,
    manifest: str,
    root: Path,
    device: torch.device,
    num_workers: int,
    evaluation_seed: int,
) -> dict[str, Any]:
    local = dict(config)
    local["test_manifest"] = manifest
    local["num_workers"] = int(num_workers)
    loader = make_loader(local, root, "test_manifest", train=False)
    if loader is None:
        raise ValueError(f"Empty evaluation manifest: {manifest}")

    arrays: dict[str, list[np.ndarray]] = {
        "mask_probability": [],
        "feasibility_score": [],
        "mask": [],
        "feasibility": [],
        "supervision": [],
        "task_id": [],
    }
    metadata: dict[str, list[str]] = {
        "training_id": [],
        "asset_uid": [],
        "object_id": [],
        "source_dataset": [],
        "object_category": [],
        "task": [],
    }
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            points = batch["points"].to(device)
            task_id = batch["task_id"].to(device)
            mask_sum = None
            feasibility_sum = None
            for model_index, model in enumerate(models):
                seed_everything(evaluation_seed + batch_index * 17 + model_index)
                output = model(points, task_id)
                mask_sum = output["mask_logits"] if mask_sum is None else mask_sum + output["mask_logits"]
                feasibility_sum = (
                    output["feasibility_logits"]
                    if feasibility_sum is None
                    else feasibility_sum + output["feasibility_logits"]
                )
            mean_mask_logit = mask_sum / len(models)
            mean_feasibility_logit = feasibility_sum / len(models)
            arrays["mask_probability"].append(sigmoid_numpy(mean_mask_logit))
            arrays["feasibility_score"].append(sigmoid_numpy(mean_feasibility_logit))
            arrays["mask"].append((batch["masks"] >= 0.5).numpy())
            arrays["feasibility"].append((batch["feasibility"] >= 0.5).numpy())
            arrays["supervision"].append((batch["channel_supervision"] >= 0.5).numpy())
            arrays["task_id"].append(batch["task_id"].numpy())
            for key in metadata:
                metadata[key].extend(str(value) for value in batch[key])

    result: dict[str, Any] = {key: np.concatenate(values, axis=0) for key, values in arrays.items()}
    result.update(metadata)
    return result


def choose_best(candidates: np.ndarray, score: Callable[[float], float]) -> tuple[float, float]:
    values = [(float(score(float(threshold))), float(threshold)) for threshold in candidates]
    best_score = max(item[0] for item in values)
    threshold = min(
        (item[1] for item in values if abs(item[0] - best_score) <= 1e-12),
        key=lambda value: abs(value - 0.5),
    )
    return threshold, best_score


def pooled_iou(probabilities: np.ndarray, targets: np.ndarray, threshold: float) -> float:
    prediction = probabilities >= threshold
    intersections = np.logical_and(prediction, targets).sum()
    unions = np.logical_or(prediction, targets).sum()
    return float(intersections / max(int(unions), 1))


def binary_f1(prediction: np.ndarray, target: np.ndarray) -> float:
    tp = np.count_nonzero(prediction & target)
    fp = np.count_nonzero(prediction & ~target)
    fn = np.count_nonzero(~prediction & target)
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def calibrate_mask_thresholds(data: dict[str, Any]) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    thresholds = np.full((len(TASKS), len(EXECUTORS)), 0.5, dtype=np.float64)
    nested: dict[str, dict[str, float]] = {}
    for task_index, task in enumerate(TASKS):
        nested[task] = {}
        for executor_index, executor in enumerate(EXECUTORS):
            if (task, executor) in OOS_PAIRS:
                continue
            subset = (
                data["supervision"][:, executor_index]
                & data["feasibility"][:, executor_index]
                & (data["task_id"] == task_index)
            )
            if not np.any(subset):
                continue
            probability = data["mask_probability"][subset, :, executor_index]
            target = data["mask"][subset, :, executor_index]
            threshold, _ = choose_best(
                MASK_GRID, lambda item: pooled_iou(probability, target, item)
            )
            thresholds[task_index, executor_index] = threshold
            nested[task][executor] = round(float(threshold), 4)
    return thresholds, nested


def calibrate_feasibility_thresholds(data: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    thresholds = np.full((len(TASKS), len(EXECUTORS)), 0.5, dtype=np.float64)
    per_executor: dict[str, float] = {}
    for executor_index, executor in enumerate(EXECUTORS):
        subset = data["supervision"][:, executor_index].copy()
        if not np.any(subset):
            continue
        scores = data["feasibility_score"][subset, executor_index].astype(np.float64)
        target = data["feasibility"][subset, executor_index]
        unique = np.unique(scores)
        candidates = np.unique(
            np.concatenate(([max(0.0, unique[0] - 1e-9)], unique, [min(1.0, unique[-1] + 1e-9)]))
        )
        threshold, _ = choose_best(candidates, lambda item: binary_f1(scores >= item, target))
        for task_index, task in enumerate(TASKS):
            if (task, executor) not in OOS_PAIRS:
                thresholds[task_index, executor_index] = threshold
        per_executor[executor] = float(threshold)
    return thresholds, per_executor


def load_frozen_thresholds(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    mask_map = payload["mask_calibration"]["thresholds"]
    feas_map = payload["feasibility_calibration"]["thresholds"]
    mask_matrix = np.full((len(TASKS), len(EXECUTORS)), 0.5, dtype=np.float64)
    feas_matrix = np.full((len(TASKS), len(EXECUTORS)), 0.5, dtype=np.float64)
    for task_index, task in enumerate(TASKS):
        for executor_index, executor in enumerate(EXECUTORS):
            if (task, executor) in OOS_PAIRS:
                continue
            mask_matrix[task_index, executor_index] = float(mask_map[task][executor])
            feas_matrix[task_index, executor_index] = float(feas_map[executor])
    return mask_matrix, feas_matrix, mask_map, feas_map


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else math.nan


def finite_mean(values: list[float]) -> float:
    kept = [value for value in values if math.isfinite(value)]
    return statistics.mean(kept) if kept else math.nan


def evaluate_ensemble(
    data: dict[str, Any],
    mask_thresholds: np.ndarray,
    feasibility_thresholds: np.ndarray,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for row_index in range(len(data["task_id"])):
        task_index = int(data["task_id"][row_index])
        task = TASKS[task_index]
        for executor_index, executor in enumerate(EXECUTORS):
            if (task, executor) in OOS_PAIRS or not bool(data["supervision"][row_index, executor_index]):
                continue
            truth = data["mask"][row_index, :, executor_index]
            prediction = (
                data["mask_probability"][row_index, :, executor_index]
                >= mask_thresholds[task_index, executor_index]
            )
            pred_feasible = bool(
                data["feasibility_score"][row_index, executor_index]
                >= feasibility_thresholds[task_index, executor_index]
            )
            gated = prediction & pred_feasible
            rows.append(
                {
                    "task": task,
                    "executor": executor,
                    "gt_feasible": bool(data["feasibility"][row_index, executor_index]),
                    "pred_feasible": pred_feasible,
                    "feasibility_probability": float(data["feasibility_score"][row_index, executor_index]),
                    "ungated_intersection": int(np.logical_and(prediction, truth).sum()),
                    "ungated_union": int(np.logical_or(prediction, truth).sum()),
                    "gated_intersection": int(np.logical_and(gated, truth).sum()),
                    "gated_union": int(np.logical_or(gated, truth).sum()),
                }
            )

    feasible = [row for row in rows if row["gt_feasible"]]
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in feasible:
        by_cell[(row["task"], row["executor"])].append(row)

    cell_u_miou = []
    cell_g_miou = []
    for cell_rows in by_cell.values():
        cell_u_miou.append(
            safe_ratio(
                sum(row["ungated_intersection"] for row in cell_rows),
                sum(row["ungated_union"] for row in cell_rows),
            )
        )
        cell_g_miou.append(
            safe_ratio(
                sum(row["gated_intersection"] for row in cell_rows),
                sum(row["gated_union"] for row in cell_rows),
            )
        )

    confusion = {executor: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for executor in EXECUTORS}
    for row in rows:
        gt = row["gt_feasible"]
        pred = row["pred_feasible"]
        bucket = "tp" if gt and pred else "fp" if pred else "fn" if gt else "tn"
        confusion[row["executor"]][bucket] += 1

    f1_values = []
    auprc_values = []
    for executor in EXECUTORS:
        c = confusion[executor]
        denom = 2 * c["tp"] + c["fp"] + c["fn"]
        if denom > 0:
            f1_values.append(2 * c["tp"] / denom)
        ee_rows = [row for row in rows if row["executor"] == executor]
        labels = [int(row["gt_feasible"]) for row in ee_rows]
        if ee_rows and any(labels):
            auprc_values.append(
                float(average_precision_score(labels, [row["feasibility_probability"] for row in ee_rows]))
            )

    positives = sum(c["tp"] + c["fn"] for c in confusion.values())
    negatives = sum(c["fp"] + c["tn"] for c in confusion.values())
    return {
        "ungated_mask_iou": finite_mean(cell_u_miou),
        "predicted_gated_mask_iou": finite_mean(cell_g_miou),
        "feasibility_macro_f1": finite_mean(f1_values),
        "feasibility_macro_auprc": finite_mean(auprc_values),
        "false_acceptance_rate": safe_ratio(sum(c["fp"] for c in confusion.values()), negatives),
        "false_rejection_rate": safe_ratio(sum(c["fn"] for c in confusion.values()), positives),
        "n_positive": len(feasible),
        "n_conditions": len(rows),
        "localization_cells": len(by_cell),
    }


def main() -> int:
    args = parse_args()
    if len(args.configs) == 1:
        config_paths = args.configs * len(args.checkpoints)
    elif len(args.configs) == len(args.checkpoints):
        config_paths = args.configs
    else:
        raise ValueError("Provide either 1 shared --configs path or 1 config per checkpoint.")

    root = Path(args.dataset_root).resolve()
    configs = [load_config(path) for path in config_paths]
    base_config = dict(configs[0])
    if args.val_manifest:
        base_config["val_manifest"] = args.val_manifest
    if args.test_manifest:
        base_config["test_manifest"] = args.test_manifest

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = [
        load_model(cfg, resolve(root, ckpt), device)
        for cfg, ckpt in zip(configs, args.checkpoints)
    ]

    if args.thresholds_json:
        mask_thresholds, feas_thresholds, mask_map, feas_map = load_frozen_thresholds(
            resolve(root, args.thresholds_json)
        )
        threshold_source = str(resolve(root, args.thresholds_json))
    else:
        val_data = collect_ensemble(
            base_config,
            models,
            manifest=base_config["val_manifest"],
            root=root,
            device=device,
            num_workers=args.num_workers,
            evaluation_seed=args.val_eval_seed,
        )
        mask_thresholds, mask_map = calibrate_mask_thresholds(val_data)
        feas_thresholds, feas_map = calibrate_feasibility_thresholds(val_data)
        threshold_source = "calibrated_on_validation"

    test_data = collect_ensemble(
        base_config,
        models,
        manifest=base_config["test_manifest"],
        root=root,
        device=device,
        num_workers=args.num_workers,
        evaluation_seed=args.test_eval_seed,
    )
    metrics = evaluate_ensemble(test_data, mask_thresholds, feas_thresholds)

    output = {
        "checkpoints": [str(resolve(root, ckpt)) for ckpt in args.checkpoints],
        "threshold_source": threshold_source,
        "mask_thresholds": mask_map,
        "feasibility_thresholds": feas_map,
        "metrics": metrics,
        "metrics_percent": {
            "ungated_mask_iou": f"{metrics['ungated_mask_iou'] * 100:.2f}%",
            "predicted_gated_mask_iou": f"{metrics['predicted_gated_mask_iou'] * 100:.2f}%",
            "feasibility_macro_f1": f"{metrics['feasibility_macro_f1'] * 100:.2f}%",
            "feasibility_macro_auprc": f"{metrics['feasibility_macro_auprc'] * 100:.2f}%",
            "false_acceptance_rate": f"{metrics['false_acceptance_rate'] * 100:.2f}%",
            "false_rejection_rate": f"{metrics['false_rejection_rate'] * 100:.2f}%",
        },
    }
    output_path = resolve(root, args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["metrics_percent"], indent=2))
    print(f"Saved full report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
