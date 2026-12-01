"""PyTorch dataset for strict five-task Multi-EE training manifests."""

from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXECUTORS, TASK_TO_INDEX, require_five_task


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}.")
            require_five_task(str(row.get("task") or ""))
            rows.append(row)
    return rows


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def normalize_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).copy()
    xyz = points[:, :3]
    xyz -= xyz.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(xyz, axis=1).max()
    if scale > 1e-8:
        xyz /= scale
    points[:, :3] = xyz
    return points


def choose_indices(point_count: int, sample_size: int, *, train: bool) -> np.ndarray:
    if point_count <= 0:
        raise ValueError("Point cloud is empty.")
    if sample_size <= 0:
        return np.arange(point_count, dtype=np.int64)
    if train:
        return np.random.choice(point_count, size=sample_size, replace=point_count < sample_size).astype(np.int64)
    if point_count >= sample_size:
        return np.linspace(0, point_count - 1, sample_size, dtype=np.int64)
    repeats = int(np.ceil(sample_size / point_count))
    return np.tile(np.arange(point_count, dtype=np.int64), repeats)[:sample_size]


class MultiEEFiveTaskDataset(Dataset):
    """Loads canonical object-task rows prepared from human review outputs."""

    def __init__(
        self,
        dataset_root: str | Path,
        manifest: str | Path,
        *,
        sample_size: int = 2048,
        train: bool = False,
        input_channels: int = 3,
        training_mask_target: str = "executor_specific",
        training_negative_supervision: str = "full",
        training_provenance_policy: str = "full",
        training_drop_all_infeasible: bool = False,
        training_data_fraction: float = 1.0,
        training_subset_seed: int = 2026,
    ) -> None:
        self.root = Path(dataset_root).resolve()
        self.manifest_path = resolve(self.root, manifest)
        self.rows = read_jsonl(self.manifest_path)
        self.sample_size = int(sample_size)
        self.train = bool(train)
        self.input_channels = int(input_channels)
        self.training_mask_target = str(training_mask_target).strip().lower()
        self.training_negative_supervision = str(training_negative_supervision).strip().lower()
        self.training_provenance_policy = str(training_provenance_policy).strip().lower()
        self.training_drop_all_infeasible = bool(training_drop_all_infeasible)
        self.training_data_fraction = float(training_data_fraction)
        self.training_subset_seed = int(training_subset_seed)
        if self.input_channels not in (3, 6):
            raise ValueError("input_channels must be 3 or 6.")
        if self.training_mask_target not in {"executor_specific", "task_union"}:
            raise ValueError(
                "training_mask_target must be 'executor_specific' or 'task_union'."
            )
        if self.training_negative_supervision not in {"full", "positive_only"}:
            raise ValueError(
                "training_negative_supervision must be 'full' or 'positive_only'."
            )
        if self.training_provenance_policy not in {
            "full", "exclude_executor_scope", "human_reviewed_only"
        }:
            raise ValueError(
                "training_provenance_policy must be 'full', "
                "'exclude_executor_scope', or 'human_reviewed_only'."
            )
        if not 0.0 < self.training_data_fraction <= 1.0:
            raise ValueError("training_data_fraction must be in (0, 1].")
        if self.train:
            self.rows = self._select_training_rows(self.rows)

    def _select_training_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected = rows
        if self.training_data_fraction < 1.0:
            assets_by_source: dict[str, set[str]] = {}
            for row in rows:
                source = str(row.get("source_dataset") or "unknown")
                asset = str(
                    row.get("asset_uid")
                    or row.get("split_key")
                    or row.get("object_id")
                    or row.get("training_id")
                )
                assets_by_source.setdefault(source, set()).add(asset)
            kept_assets: set[str] = set()
            for source, assets in sorted(assets_by_source.items()):
                ranked = sorted(
                    assets,
                    key=lambda asset: hashlib.sha256(
                        f"{self.training_subset_seed}:{source}:{asset}".encode("utf-8")
                    ).hexdigest(),
                )
                keep_count = max(1, math.ceil(len(ranked) * self.training_data_fraction))
                kept_assets.update(ranked[:keep_count])
            selected = [
                row
                for row in selected
                if str(
                    row.get("asset_uid")
                    or row.get("split_key")
                    or row.get("object_id")
                    or row.get("training_id")
                )
                in kept_assets
            ]
        if self.training_drop_all_infeasible:
            selected = [
                row
                for row in selected
                if any(float(value) >= 0.5 for value in row.get("feasibility", []))
            ]
        return selected

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        points_path = resolve(self.root, str(row["point_cloud_path"]))
        masks_path = resolve(self.root, str(row["multi_channel_mask_path"]))
        points = np.load(points_path, allow_pickle=False)
        masks = np.load(masks_path, allow_pickle=False)
        if points.ndim != 2 or points.shape[1] not in (3, 6):
            raise ValueError(f"Bad point shape {points.shape}: {points_path}")
        if masks.ndim != 2 or masks.shape != (points.shape[0], len(EXECUTORS)):
            raise ValueError(f"Bad mask shape {masks.shape}; expected {(points.shape[0], len(EXECUTORS))}: {masks_path}")
        if self.input_channels == 6 and points.shape[1] < 6:
            points = np.concatenate([points[:, :3], np.zeros_like(points[:, :3])], axis=1)
        points = normalize_points(points[:, : self.input_channels])
        indices = choose_indices(points.shape[0], self.sample_size, train=self.train)
        supervision = np.asarray(row.get("channel_supervision", [1] * len(EXECUTORS)), dtype=np.float32)
        feasibility = np.asarray(row.get("feasibility", (masks.sum(axis=0) > 0).astype(int)), dtype=np.float32)
        binary_masks = (masks > 0).astype(np.float32)
        if self.train and self.training_mask_target == "task_union":
            feasible = feasibility >= 0.5
            union = (
                binary_masks[:, feasible].max(axis=1)
                if feasible.any()
                else np.zeros(binary_masks.shape[0], dtype=np.float32)
            )
            binary_masks = np.zeros_like(binary_masks)
            binary_masks[:, feasible] = union[:, None]
        if self.train and self.training_negative_supervision == "positive_only":
            supervision = supervision * (feasibility >= 0.5).astype(np.float32)
        if self.train and self.training_provenance_policy != "full":
            provenance = row.get("annotation_provenance_by_executor") or {}
            for executor_index, executor in enumerate(EXECUTORS):
                category = str((provenance.get(executor) or {}).get("category") or "")
                if self.training_provenance_policy == "exclude_executor_scope":
                    keep = category != "executor_scope_protocol_derived_infeasible"
                else:
                    keep = category in {
                        "human_reviewed_existing_combo",
                        "human_refined_from_protocol_completion",
                    }
                supervision[executor_index] *= float(keep)
        return {
            "points": torch.from_numpy(points[indices].astype(np.float32)),
            "masks": torch.from_numpy(binary_masks[indices]),
            "task_id": torch.tensor(TASK_TO_INDEX[require_five_task(str(row["task"]))], dtype=torch.long),
            "channel_supervision": torch.from_numpy(supervision),
            "feasibility": torch.from_numpy(feasibility),
            "training_id": str(row.get("training_id") or ""),
            "object_id": str(row.get("object_id") or ""),
            "source_asset_id": str(row.get("source_asset_id") or ""),
            "asset_uid": str(row.get("asset_uid") or ""),
            "split_key": str(row.get("split_key") or ""),
            "source_dataset": str(row.get("source_dataset") or ""),
            "object_category": str(row.get("object_category") or ""),
            "point_cloud_path": str(row.get("point_cloud_path") or ""),
            "multi_channel_mask_path": str(row.get("multi_channel_mask_path") or ""),
            "task": str(row["task"]),
        }
