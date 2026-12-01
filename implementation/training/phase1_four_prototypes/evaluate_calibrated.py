#!/usr/bin/env python3
"""Calibrate thresholds on validation and evaluate a phase-1 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ..evaluate_calibrated import (
    calibrate_thresholds,
    collect_logits,
    parse_grid,
    write_matrix_csv,
)
from ..train import apply_enabled_executors, load_config, make_loader, resolve, save_json, seed_everything
from .metrics import Phase1MetricAccumulator
from .model import build_phase1_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--val-manifest", default="")
    parser.add_argument("--test-manifest", default="")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-matrix-csv", default="")
    parser.add_argument("--thresholds-json", default="")
    parser.add_argument("--reuse-thresholds", action="store_true")
    parser.add_argument(
        "--mask-threshold-grid",
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
    )
    parser.add_argument(
        "--feasibility-threshold-grid",
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
    )
    parser.add_argument("--feasibility-gate", action="store_true")
    parser.add_argument(
        "--oracle-feasibility-gate",
        action="store_true",
        help="Gate masks with ground-truth feasibility to measure the localization upper bound.",
    )
    parser.add_argument("--small-part-max-fraction", type=float, default=0.02)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def load_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device):
    model = build_phase1_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate(
    model,
    loader,
    *,
    device: torch.device,
    config: dict[str, Any],
    mask_thresholds: list[float],
    feasibility_thresholds: list[float],
    feasibility_gate: bool | str,
    small_part_max_fraction: float,
) -> dict[str, Any]:
    metric = Phase1MetricAccumulator(
        small_part_max_fraction=small_part_max_fraction,
        mask_thresholds=mask_thresholds,
        feasibility_thresholds=feasibility_thresholds,
        feasibility_gate=feasibility_gate,
    )
    with torch.no_grad():
        for batch in loader:
            points = batch["points"].to(device)
            task_id = batch["task_id"].to(device)
            tensor_batch = {
                "masks": batch["masks"].to(device),
                "channel_supervision": batch["channel_supervision"].to(device),
                "feasibility": batch["feasibility"].to(device),
            }
            apply_enabled_executors(tensor_batch, config)
            outputs = model(points, task_id)
            metric.update(
                outputs,
                tensor_batch["masks"],
                tensor_batch["feasibility"],
                tensor_batch["channel_supervision"],
                task_id,
            )
    return metric.compute()


def main() -> int:
    args = parse_args()
    if args.feasibility_gate and args.oracle_feasibility_gate:
        raise ValueError("Choose either predicted or oracle feasibility gate, not both.")
    config = load_config(args.config)
    seed_everything(int(config.get("seed", 2026)))
    dataset_root = Path(args.dataset_root or config["dataset_root"]).resolve()
    if args.val_manifest:
        config["val_manifest"] = args.val_manifest
    if args.test_manifest:
        config["test_manifest"] = args.test_manifest
    device = torch.device(
        args.device or config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_model(config, resolve(dataset_root, args.checkpoint), device)
    thresholds_path = resolve(dataset_root, args.thresholds_json) if args.thresholds_json else None
    if args.reuse_thresholds:
        if thresholds_path is None or not thresholds_path.exists():
            raise FileNotFoundError("--reuse-thresholds requires an existing --thresholds-json.")
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8-sig"))
    else:
        val_loader = make_loader(config, dataset_root, "val_manifest", train=False)
        if val_loader is None:
            raise ValueError("Validation manifest contains no rows; cannot calibrate thresholds.")
        thresholds = calibrate_thresholds(
            collect_logits(model, val_loader, device=device, config=config),
            mask_grid=parse_grid(args.mask_threshold_grid),
            feasibility_grid=parse_grid(args.feasibility_threshold_grid),
        )
        if thresholds_path is not None:
            save_json(thresholds_path, thresholds)
    test_loader = make_loader(config, dataset_root, "test_manifest", train=False)
    if test_loader is None:
        raise ValueError("Test manifest contains no rows.")
    seed_everything(int(config.get("seed", 2026)))
    metrics = evaluate(
        model,
        test_loader,
        device=device,
        config=config,
        mask_thresholds=[float(value) for value in thresholds["mask_thresholds"]],
        feasibility_thresholds=[float(value) for value in thresholds["feasibility_thresholds"]],
        feasibility_gate=("oracle" if args.oracle_feasibility_gate else bool(args.feasibility_gate)),
        small_part_max_fraction=float(args.small_part_max_fraction),
    )
    payload = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset_root": dataset_root.as_posix(),
        "feasibility_gate": (
            "oracle" if args.oracle_feasibility_gate else "predicted" if args.feasibility_gate else "none"
        ),
        "thresholds": thresholds,
        "metrics": metrics,
    }
    output_json = resolve(dataset_root, args.output_json)
    save_json(output_json, payload)
    matrix_csv = (
        resolve(dataset_root, args.output_matrix_csv)
        if args.output_matrix_csv
        else output_json.with_name(output_json.stem + "_task_executor_matrix.csv")
    )
    write_matrix_csv(metrics, matrix_csv)
    print(json.dumps({"output_json": str(output_json), "matrix_csv": str(matrix_csv)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
