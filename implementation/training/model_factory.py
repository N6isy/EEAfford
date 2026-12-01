"""Model factory for Multi-EE training experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .backbones import PointNetMLPBackbone, PointNeXtBackbone
from .constants import EXECUTORS, TASKS
from .executor_conditioning import TaskExecutorConditionHead
from .model import TaskExecutorPointNet
from .openad_adapted.model import build_openad_adapted
from .laso_adapted.model import build_laso_adapted


LEGACY_POINTNET_TYPES = {
    "",
    "pointnet",
    "pointnet_shared4",
    "task_executor_pointnet",
    "baseline_task_executor_pointnet",
}


def _resolve_project_path(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    dataset_root = Path(str(config.get("dataset_root") or "."))
    candidates = [Path.cwd() / path, dataset_root / path, Path(__file__).resolve().parents[1] / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _condition_mode(config: dict[str, Any]) -> str:
    mode = str(config.get("executor_condition_mode") or "").strip()
    if mode:
        return mode
    legacy = str(config.get("executor_mode") or "learnable").strip()
    mapping = {
        "learnable": "learnable_id",
        "one_hot": "one_hot_id",
    }
    return mapping.get(legacy, "learnable_id")


class BackboneTaskExecutorModel(nn.Module):
    """Run a point backbone, then the shared Multi-EE task/executor head."""

    def __init__(self, backbone: nn.Module, head: TaskExecutorConditionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, points: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(points)
        return self.head(features, task_id)


class Direct20TaskExecutorModel(nn.Module):
    """Direct 5-task x 4-executor segmentation baseline.

    The model predicts all 20 task-executor channels, then selects the four
    executor channels matching the current row's task so existing losses and
    metrics remain comparable to the Multi-EE models.
    """

    def __init__(self, backbone: nn.Module, *, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = backbone
        self.task_count = len(TASKS)
        self.executor_count = len(EXECUTORS)
        self.channel_count = self.task_count * self.executor_count
        feature_dim = int(getattr(backbone, "out_channels"))
        self.point_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.channel_count),
        )
        self.feasibility_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.channel_count),
        )

    def _select_task_channels(self, values: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        offsets = task_id.to(values.device) * self.executor_count
        executor_offsets = torch.arange(self.executor_count, device=values.device)
        indices = offsets[:, None] + executor_offsets[None, :]
        if values.ndim == 3:
            return values.gather(2, indices[:, None, :].expand(-1, values.shape[1], -1))
        if values.ndim == 2:
            return values.gather(1, indices)
        raise ValueError(f"Unsupported direct20 tensor shape: {tuple(values.shape)}")

    def forward(self, points: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        point_features = self.backbone(points)
        full_mask_logits = self.point_head(point_features)
        global_features = point_features.max(dim=1).values
        full_feasibility_logits = self.feasibility_head(global_features)
        return {
            "mask_logits": self._select_task_channels(full_mask_logits, task_id),
            "feasibility_logits": self._select_task_channels(full_feasibility_logits, task_id),
            "full_mask_logits": full_mask_logits,
            "full_feasibility_logits": full_feasibility_logits,
        }


def build_legacy_pointnet(config: dict[str, Any]) -> TaskExecutorPointNet:
    return TaskExecutorPointNet(
        input_channels=int(config.get("input_channels", 3)),
        hidden_dim=int(config.get("hidden_dim", 128)),
        task_dim=int(config.get("task_dim", 64)),
        executor_dim=int(config.get("executor_dim", 64)),
        executor_mode=str(config.get("executor_mode", "learnable")),
        executor_token_permutation=config.get("executor_token_permutation"),
    )


def build_conditioned_model(config: dict[str, Any], *, backbone_name: str) -> BackboneTaskExecutorModel:
    input_channels = int(config.get("input_channels", 3))
    hidden_dim = int(config.get("hidden_dim", 128))
    if backbone_name == "pointnext":
        pointnext_root = Path(
            str(
                config.get(
                    "pointnext_root",
                    "./external/backbones/PointNeXt-master",
                )
            )
        )
        backbone = PointNeXtBackbone(
            pointnext_root=pointnext_root,
            pointnext_cfg=config.get("pointnext_cfg", "cfgs/shapenetpart/pointnext-s.yaml"),
            input_channels=input_channels,
            width=config.get("pointnext_width"),
            decoder_stages=int(config.get("pointnext_decoder_stages", 4)),
            decoder_layers=int(config.get("pointnext_decoder_layers", 2)),
        )
    elif backbone_name in {"pointnet_mlp", "pointnet"}:
        backbone = PointNetMLPBackbone(input_channels=input_channels, hidden_dim=hidden_dim)
    else:
        raise ValueError(f"Unknown backbone {backbone_name!r}.")

    specs_path = config.get("executor_specs_path")
    if specs_path:
        specs_path = _resolve_project_path(str(specs_path), config)
    head = TaskExecutorConditionHead(
        point_feature_dim=int(getattr(backbone, "out_channels")),
        hidden_dim=hidden_dim,
        task_dim=int(config.get("task_dim", 64)),
        executor_dim=int(config.get("executor_dim", 64)),
        executor_attr_dim=int(config.get("executor_attr_dim", 64)),
        executor_condition_mode=_condition_mode(config),
        executor_specs_path=specs_path,
        dataset_root=config.get("dataset_root"),
        cross_attention_heads=int(config.get("cross_attention_heads", 4)),
        use_point_cross_attention=bool(config.get("use_point_cross_attention", False)),
        use_executor_relation_graph=bool(config.get("use_executor_relation_graph", False)),
        executor_relation_graph_layers=int(config.get("executor_relation_graph_layers", 1)),
        feasibility_mask_coupling=str(config.get("feasibility_mask_coupling", "")),
        feasibility_gate_strength=float(config.get("feasibility_gate_strength", 1.0)),
        executor_attribute_dropout=float(config.get("executor_attribute_dropout", 0.0)),
    )
    return BackboneTaskExecutorModel(backbone, head)


def build_direct20_model(config: dict[str, Any], *, backbone_name: str) -> Direct20TaskExecutorModel:
    input_channels = int(config.get("input_channels", 3))
    hidden_dim = int(config.get("hidden_dim", 128))
    if backbone_name == "pointnext":
        pointnext_root = Path(
            str(
                config.get(
                    "pointnext_root",
                    "./external/backbones/PointNeXt-master",
                )
            )
        )
        backbone = PointNeXtBackbone(
            pointnext_root=pointnext_root,
            pointnext_cfg=config.get("pointnext_cfg", "cfgs/shapenetpart/pointnext-s.yaml"),
            input_channels=input_channels,
            width=config.get("pointnext_width"),
            decoder_stages=int(config.get("pointnext_decoder_stages", 4)),
            decoder_layers=int(config.get("pointnext_decoder_layers", 2)),
        )
    elif backbone_name in {"pointnet_mlp", "pointnet"}:
        backbone = PointNetMLPBackbone(input_channels=input_channels, hidden_dim=hidden_dim)
    else:
        raise ValueError(
            f"Unsupported direct20 backbone {backbone_name!r}. "
            "Currently available: pointnet_mlp, pointnext."
        )
    return Direct20TaskExecutorModel(backbone, hidden_dim=hidden_dim)


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build a model from a training JSON config.

    Old configs do not define model_type/backbone. They keep using the original
    TaskExecutorPointNet class so existing PointNet checkpoints remain loadable.
    """

    model_type = str(config.get("model_type") or "").strip().lower()
    backbone_name = str(config.get("backbone") or "").strip().lower()
    if not model_type and not backbone_name:
        return build_legacy_pointnet(config)
    if model_type in LEGACY_POINTNET_TYPES and not config.get("executor_condition_mode"):
        return build_legacy_pointnet(config)
    if model_type in {"direct20", "direct20_segmentation", "direct_task_executor_segmentation"}:
        return build_direct20_model(config, backbone_name=backbone_name or "pointnet_mlp")
    if model_type in {"openad_adapted", "openad_independent_sigmoid"}:
        return build_openad_adapted(config)
    if model_type in {"laso_adapted", "laso_query_adapted"}:
        return build_laso_adapted(config)
    if "pointnext" in model_type or backbone_name == "pointnext":
        return build_conditioned_model(config, backbone_name="pointnext")
    if model_type in {"executor_attribute", "conditioned_pointnet", "pointnet_conditioned"}:
        return build_conditioned_model(config, backbone_name=backbone_name or "pointnet_mlp")
    if backbone_name in {"pointnet_mlp", "pointnet"}:
        return build_conditioned_model(config, backbone_name=backbone_name)
    raise ValueError(f"Unsupported model_type={model_type!r}, backbone={backbone_name!r}.")
