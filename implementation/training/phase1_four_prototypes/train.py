#!/usr/bin/env python3
"""Train an isolated phase-1 four-prototype experiment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..train import (
    apply_enabled_executors,
    load_config,
    make_loader,
    resolve,
    seed_everything,
)
from .losses import compute_phase1_loss
from .metrics import Phase1MetricAccumulator
from .model import build_phase1_model


def save_json(path: Path, value: Any) -> None:
    """Atomically publish JSON so status readers never observe truncation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=0, help="Override epochs for smoke tests.")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--resume", default="", help="Resume model/optimizer/scheduler from a checkpoint.")
    parser.add_argument(
        "--warmstart",
        default="",
        help="Load model weights only, allowing explicitly configured new decoder parameters.",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Accepted for command compatibility.")
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    max_batches: int = 0,
) -> dict[str, Any]:
    train = optimizer is not None
    model.train(train)
    metric = Phase1MetricAccumulator()
    loss_sums: dict[str, float] = {}
    steps = 0
    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        points = batch["points"].to(device, non_blocking=True)
        task_id = batch["task_id"].to(device, non_blocking=True)
        tensor_batch = {
            "masks": batch["masks"].to(device, non_blocking=True),
            "channel_supervision": batch["channel_supervision"].to(device, non_blocking=True),
            "feasibility": batch["feasibility"].to(device, non_blocking=True),
        }
        apply_enabled_executors(tensor_batch, config)
        with torch.set_grad_enabled(train):
            outputs = model(points, task_id)
            losses = compute_phase1_loss(
                outputs,
                tensor_batch,
                lambda_dice=float(config.get("lambda_dice", 1.0)),
                lambda_feasibility=float(config.get("lambda_feasibility", 0.5)),
                lambda_empty_area=float(config.get("lambda_empty_area", 0.25)),
                lambda_counterfactual=float(config.get("lambda_counterfactual", 0.0)),
                counterfactual_margin=float(config.get("counterfactual_margin", 0.5)),
                feasibility_positive_weight=config.get(
                    "feasibility_positive_weight"
                ),
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config.get("max_grad_norm", 1.0))
                )
                optimizer.step()
        for name, value in losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + float(value.detach().cpu())
        metric.update(
            outputs,
            tensor_batch["masks"],
            tensor_batch["feasibility"],
            tensor_batch["channel_supervision"],
            task_id,
        )
        steps += 1
    result = {f"loss_{name}": value / max(steps, 1) for name, value in loss_sums.items()}
    result.update(metric.compute())
    return result


def _checkpoint(
    *,
    epoch: int,
    config: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "config": config,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    dataset_root = Path(args.dataset_root or config["dataset_root"]).resolve()
    output_dir = resolve(dataset_root, args.output_dir or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device or config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    seed_everything(int(config.get("seed", 2026)))
    train_loader = make_loader(config, dataset_root, "train_manifest", train=True)
    val_loader = make_loader(config, dataset_root, "val_manifest", train=False)
    if train_loader is None:
        raise ValueError("Training manifest contains no rows.")

    model = build_phase1_model(config).to(device)
    base_learning_rate = float(config.get("learning_rate", 1e-3))
    high_lr_substrings = tuple(
        str(value)
        for value in config.get("high_lr_parameter_substrings", [])
    )
    if high_lr_substrings:
        high_lr_parameters = []
        base_parameters = []
        for name, parameter in model.named_parameters():
            (
                high_lr_parameters
                if any(value in name for value in high_lr_substrings)
                else base_parameters
            ).append(parameter)
        optimizer_groups = [
            {"params": base_parameters, "lr": base_learning_rate},
            {
                "params": high_lr_parameters,
                "lr": float(
                    config.get("high_parameter_learning_rate", 1e-3)
                ),
            },
        ]
    else:
        optimizer_groups = [{"params": list(model.parameters()), "lr": base_learning_rate}]
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(args.epochs or config.get("epochs", 100))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    start_epoch = 1
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_iou = -1.0
    best_joint = -1.0
    warmstart_audit: dict[str, Any] | None = None
    if args.resume and args.warmstart:
        raise ValueError("--resume and --warmstart are mutually exclusive.")
    if args.warmstart:
        state = torch.load(args.warmstart, map_location=device, weights_only=False)
        load_result = model.load_state_dict(state["model_state"], strict=False)
        missing = sorted(load_result.missing_keys)
        unexpected = sorted(load_result.unexpected_keys)
        allowed_missing_prefixes = tuple(
            str(value)
            for value in config.get(
                "warmstart_allowed_missing_prefixes",
                ["head.alignment_gate."],
            )
        )
        disallowed_missing = [
            key
            for key in missing
            if not key.startswith(allowed_missing_prefixes)
        ]
        allowed_unexpected_prefixes = tuple(
            str(value)
            for value in config.get(
                "warmstart_allowed_unexpected_prefixes",
                [],
            )
        )
        disallowed_unexpected = [
            key
            for key in unexpected
            if not key.startswith(allowed_unexpected_prefixes)
        ]
        if disallowed_unexpected or disallowed_missing:
            raise ValueError(
                "Unsafe warm-start mismatch: "
                f"missing={missing}, unexpected={unexpected}"
            )
        warmstart_audit = {
            "path": str(Path(args.warmstart).resolve()),
            "source_epoch": state.get("epoch"),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if state.get("scheduler_state"):
            scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = int(state.get("epoch", 0)) + 1
        history_path = output_dir / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        best_score = max(
            [float(row.get("val", {}).get("macro_iou", -1.0)) for row in history] or [-1.0]
        )
        best_iou = best_score
        best_joint = max(
            [
                float(row.get("validation_joint_hmean", -1.0))
                for row in history
            ]
            or [-1.0]
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    save_json(
        output_dir / "run_metadata.json",
        {
            "config_path": str(Path(args.config).resolve()),
            "parameter_count": parameter_count,
            "device": str(device),
            "isolation_root": str(Path(__file__).resolve().parent),
            "warmstart": warmstart_audit,
        },
    )
    for epoch in range(start_epoch, epochs + 1):
        warmup_epochs = int(
            config.get(
                "warmup_new_parameters_epochs",
                config.get("alignment_only_epochs", 0),
            )
        )
        warmup_only = epoch <= warmup_epochs
        warmup_substrings = tuple(
            str(value)
            for value in config.get(
                "warmup_parameter_substrings",
                [".alignment_gate."],
            )
        )
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(
                (not warmup_only)
                or any(value in name for value in warmup_substrings)
            )
        train_metrics = run_epoch(
            model,
            train_loader,
            device=device,
            config=config,
            optimizer=optimizer,
            max_batches=int(args.max_train_batches),
        )
        val_metrics = (
            run_epoch(
                model,
                val_loader,
                device=device,
                config=config,
                optimizer=None,
                max_batches=int(args.max_val_batches),
            )
            if val_loader is not None
            else {}
        )
        val_iou = float(val_metrics.get("macro_iou", 0.0))
        val_f1 = float(val_metrics.get("macro_feasibility_f1", 0.0))
        joint_hmean = (
            2.0 * val_iou * val_f1 / max(val_iou + val_f1, 1e-12)
        )
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation_joint_hmean": joint_hmean,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        scheduler.step()
        state = _checkpoint(
            epoch=epoch,
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )
        torch.save(state, output_dir / "latest.pt")
        score = (
            joint_hmean
            if str(config.get("checkpoint_selection", "macro_iou"))
            == "joint_hmean"
            else val_iou
        )
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(state, output_dir / "best_iou.pt")
        if joint_hmean > best_joint:
            best_joint = joint_hmean
            torch.save(state, output_dir / "best_joint.pt")
        if score > best_score:
            best_score = score
            torch.save(state, output_dir / "best.pt")
        save_json(output_dir / "history.json", history)

    save_json(output_dir / "resolved_config.json", config)
    print(
        f"Phase-1 training complete. best_macro_iou={best_score:.6f} output_dir={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
