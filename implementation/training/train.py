#!/usr/bin/env python3
"""Train the initial strict five-task Multi-EE baseline."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .constants import EXECUTOR_TO_INDEX
from .dataset import MultiEEFiveTaskDataset
from .losses import compute_loss
from .metrics import MetricAccumulator
from .model_factory import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the five-task TaskExecutorPointNet baseline.")
    parser.add_argument("--config", required=True, help="JSON experiment config.")
    parser.add_argument("--dataset-root", default="", help="Override dataset_root from config.")
    parser.add_argument("--output-dir", default="", help="Override output_dir from config.")
    parser.add_argument("--device", default="", help="Override device, for example cuda:0 or cpu.")
    parser.add_argument("--epochs", type=int, default=0, help="Override epochs for smoke tests.")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader workers; use 0 for restricted smoke tests.")
    parser.add_argument("--resume", default="", help="Resume model, optimizer, scheduler, history, and RNG state.")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging for this run.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging for this run.")
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8-sig") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("Training config must be a JSON object.")
    return config


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten_for_logging(prefix: str, values: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, bool):
            flat[name] = float(value)
        elif isinstance(value, (int, float)):
            flat[name] = float(value)
        elif isinstance(value, dict):
            flat.update(flatten_for_logging(name, value))
    return flat


def wandb_enabled(config: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.no_wandb:
        return False
    if args.wandb:
        return True
    wandb_config = config.get("wandb", {})
    if isinstance(wandb_config, dict):
        return bool(wandb_config.get("enabled", False))
    return bool(wandb_config)


def init_wandb(
    config: dict[str, Any],
    args: argparse.Namespace,
    *,
    dataset_root: Path,
    output_dir: Path,
):
    if not wandb_enabled(config, args):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "Weights & Biases logging is enabled, but wandb is not installed. "
            "Install it with: python -m pip install wandb"
        ) from exc

    wandb_config = config.get("wandb", {})
    if not isinstance(wandb_config, dict):
        wandb_config = {}
    run_config = dict(config)
    run_config["dataset_root_resolved"] = str(dataset_root)
    run_config["output_dir_resolved"] = str(output_dir)
    init_kwargs: dict[str, Any] = {
        "project": wandb_config.get("project", "multiee-affordance"),
        "name": wandb_config.get("name") or config.get("experiment_name"),
        "config": run_config,
        "dir": str(output_dir),
        "mode": os.environ.get("WANDB_MODE") or wandb_config.get("mode", "online"),
        "resume": wandb_config.get("resume", "allow"),
    }
    for optional_key in ("entity", "group", "job_type", "tags", "notes", "id"):
        if wandb_config.get(optional_key):
            init_kwargs[optional_key] = wandb_config[optional_key]
    run = wandb.init(**init_kwargs)
    return run


def make_loader(
    config: dict[str, Any],
    dataset_root: Path,
    manifest_key: str,
    *,
    train: bool,
) -> DataLoader | None:
    value = str(config.get(manifest_key) or "").strip()
    if not value:
        return None
    dataset = MultiEEFiveTaskDataset(
        dataset_root,
        value,
        sample_size=int(config.get("sample_size", 2048)),
        train=train,
        input_channels=int(config.get("input_channels", 3)),
        training_mask_target=str(config.get("training_mask_target", "executor_specific")),
        training_negative_supervision=str(
            config.get("training_negative_supervision", "full")
        ),
        training_provenance_policy=str(config.get("training_provenance_policy", "full")),
        training_drop_all_infeasible=bool(
            config.get("training_drop_all_infeasible", False)
        ),
        training_data_fraction=float(config.get("training_data_fraction", 1.0)),
        training_subset_seed=int(config.get("training_subset_seed", 2026)),
    )
    if len(dataset) == 0:
        return None
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 8)),
        shuffle=train,
        num_workers=int(config.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def apply_enabled_executors(batch: dict[str, torch.Tensor], config: dict[str, Any]) -> None:
    raw = config.get("enabled_executors")
    if not raw:
        return
    enabled = [str(item).strip() for item in raw if str(item).strip()] if isinstance(raw, list) else [str(raw).strip()]
    mask = torch.zeros_like(batch["channel_supervision"])
    for executor in enabled:
        if executor not in EXECUTOR_TO_INDEX:
            raise ValueError(f"Unknown enabled executor {executor!r}.")
        mask[:, EXECUTOR_TO_INDEX[executor]] = 1.0
    batch["channel_supervision"] = batch["channel_supervision"] * mask


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    max_batches: int = 0,
) -> dict[str, Any]:
    train = optimizer is not None
    model.train(train)
    metric = MetricAccumulator()
    loss_sums: dict[str, float] = {}
    steps = 0
    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        points = batch["points"].to(device)
        task_id = batch["task_id"].to(device)
        tensor_batch = {
            "masks": batch["masks"].to(device),
            "channel_supervision": batch["channel_supervision"].to(device),
            "feasibility": batch["feasibility"].to(device),
        }
        apply_enabled_executors(tensor_batch, config)
        with torch.set_grad_enabled(train):
            outputs = model(points, task_id)
            losses = compute_loss(
                outputs,
                tensor_batch,
                lambda_dice=float(config.get("lambda_dice", 1.0)),
                lambda_feasibility=float(config.get("lambda_feasibility", 0.5)),
                lambda_relation=float(config.get("lambda_relation", 0.0)),
                lambda_empty_area=float(config.get("lambda_empty_area", 0.25)),
                lambda_feasibility_mask_consistency=float(
                    config.get("lambda_feasibility_mask_consistency", 0.0)
                ),
                min_relation_points=float(config.get("min_relation_points", 4.0)),
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("max_grad_norm", 1.0)))
                optimizer.step()
        for name, value in losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + float(value.detach().cpu())
        metric.update(
            outputs["mask_logits"].detach(),
            tensor_batch["masks"],
            outputs["feasibility_logits"].detach(),
            tensor_batch["feasibility"],
            tensor_batch["channel_supervision"],
            task_id,
        )
        steps += 1
    result = {f"loss_{name}": value / max(steps, 1) for name, value in loss_sums.items()}
    result.update(metric.compute())
    return result


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def reconstruct_cosine_scheduler(
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    optimizer: torch.optim.Optimizer,
    *,
    completed_epochs: int,
    total_epochs: int,
    base_learning_rate: float,
) -> None:
    """Reconstruct old checkpoints that predate scheduler_state persistence."""
    progress = min(max(int(completed_epochs), 0), max(int(total_epochs), 1))
    ratio = 0.5 * (1.0 + np.cos(np.pi * progress / max(int(total_epochs), 1)))
    learning_rate = float(base_learning_rate) * float(ratio)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        group.setdefault("initial_lr", float(base_learning_rate))
    scheduler.last_epoch = progress
    scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
    scheduler._step_count = progress + 1


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.num_workers >= 0:
        config["num_workers"] = int(args.num_workers)
    dataset_root = Path(args.dataset_root or config["dataset_root"]).resolve()
    output_dir = resolve(dataset_root, args.output_dir or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(int(config.get("seed", 2026)))
    wandb_run = init_wandb(config, args, dataset_root=dataset_root, output_dir=output_dir)

    train_loader = make_loader(config, dataset_root, "train_manifest", train=True)
    val_loader = make_loader(config, dataset_root, "val_manifest", train=False)
    if train_loader is None:
        raise ValueError("Training manifest contains no rows.")

    model = build_model(config).to(device)
    wandb_config = config.get("wandb", {})
    if wandb_run is not None and isinstance(wandb_config, dict) and wandb_config.get("watch_model", False):
        wandb_run.watch(model, log=str(wandb_config.get("watch_log", "gradients")), log_freq=int(wandb_config.get("watch_log_freq", 100)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(args.epochs or config.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    history: list[dict[str, Any]] = []
    best_score = -1.0
    start_epoch = 1

    if args.resume:
        resume_path = resolve(dataset_root, args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        completed_epoch = int(checkpoint.get("epoch", 0))
        history_path = output_dir / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8-sig"))
            history = [row for row in history if int(row.get("epoch", 0)) <= completed_epoch]
        if checkpoint.get("scheduler_state"):
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        else:
            reconstruct_cosine_scheduler(
                scheduler,
                optimizer,
                completed_epochs=completed_epoch,
                total_epochs=epochs,
                base_learning_rate=float(config.get("learning_rate", 1e-3)),
            )
        restore_rng_state(checkpoint.get("rng_state"))
        start_epoch = completed_epoch + 1
        best_score = max(
            [float(row.get("val", {}).get("macro_iou", -1.0)) for row in history]
            or [float(checkpoint.get("val_metrics", {}).get("macro_iou", -1.0))]
        )
        print(
            f"Resuming from {resume_path}: completed_epoch={completed_epoch}, "
            f"start_epoch={start_epoch}, target_epochs={epochs}, best_macro_iou={best_score:.6f}"
        )

    for epoch in range(start_epoch, epochs + 1):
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
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        if wandb_run is not None:
            log_payload: dict[str, float] = {
                "epoch": float(epoch),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            log_payload.update(flatten_for_logging("train", train_metrics))
            log_payload.update(flatten_for_logging("val", val_metrics))
            wandb_run.log(log_payload, step=epoch)
        checkpoint = {
            "epoch": epoch,
            "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": capture_rng_state(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        score = float(val_metrics.get("macro_iou", train_metrics.get("macro_iou", 0.0)))
        is_best = score > best_score
        if is_best:
            best_score = score
        scheduler.step()
        checkpoint["scheduler_state"] = scheduler.state_dict()
        checkpoint["rng_state"] = capture_rng_state()
        torch.save(checkpoint, output_dir / "latest.pt")
        if is_best:
            torch.save(checkpoint, output_dir / "best.pt")
        save_json(output_dir / "history.json", history)

    save_json(output_dir / "resolved_config.json", config)
    if wandb_run is not None:
        wandb_run.summary["best_macro_iou"] = best_score
        if isinstance(wandb_config, dict) and wandb_config.get("log_checkpoints", False):
            import wandb

            artifact = wandb.Artifact(f"{wandb_run.name}-checkpoint", type="model")
            best_path = output_dir / "best.pt"
            history_path = output_dir / "history.json"
            config_path = output_dir / "resolved_config.json"
            if best_path.exists():
                artifact.add_file(str(best_path), name="best.pt")
            if history_path.exists():
                artifact.add_file(str(history_path), name="history.json")
            if config_path.exists():
                artifact.add_file(str(config_path), name="resolved_config.json")
            wandb_run.log_artifact(artifact)
        wandb_run.finish()
    print(f"Training complete. best_macro_iou={best_score:.6f} output_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
