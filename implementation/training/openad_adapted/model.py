"""OpenAD PointNet++ adapted to independent executor queries.

The point encoder and 512-D cosine matching follow the official OpenAD PN2
implementation. Unlike OpenAD's mutually exclusive class softmax, this model
selects four task-executor CLIP queries and returns independent mask logits.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..constants import EXECUTORS, TASKS


def _load_official_pointnet_util(openad_root: Path) -> ModuleType:
    path = openad_root / "models" / "pointnet_util.py"
    if not path.exists():
        raise FileNotFoundError(f"Missing official OpenAD PointNet++ utilities: {path}")
    spec = importlib.util.spec_from_file_location("multiee_openad_pointnet_util", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load OpenAD PointNet++ utilities: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfficialOpenADPN2PointEncoder(nn.Module):
    """The official OpenAD PN2 point path, stopping before text softmax."""

    out_channels = 512

    def __init__(
        self,
        *,
        openad_root: str | Path,
        input_channels: int = 3,
        width_multiplier: float = 1.0,
    ) -> None:
        super().__init__()
        if int(input_channels) != 3:
            raise ValueError("The OpenAD PN2 baseline requires XYZ-only input.")
        self.width_multiplier = float(width_multiplier)
        if not 0.25 <= self.width_multiplier <= 1.0:
            raise ValueError("OpenAD width_multiplier must be in [0.25, 1.0].")

        def channel(value: int) -> int:
            if abs(self.width_multiplier - 1.0) <= 1e-12:
                return int(value)
            return max(8, int(round(value * self.width_multiplier / 8.0)) * 8)

        util = _load_official_pointnet_util(Path(openad_root).resolve())
        sa1_mlps = [
            [channel(32), channel(32), channel(64)],
            [channel(64), channel(64), channel(128)],
            [channel(64), channel(96), channel(128)],
        ]
        sa1_out = sum(branch[-1] for branch in sa1_mlps)
        self.sa1 = util.PointNetSetAbstractionMsg(
            512,
            [0.1, 0.2, 0.4],
            [32, 64, 128],
            3,
            sa1_mlps,
        )
        sa2_mlps = [
            [channel(128), channel(128), channel(256)],
            [channel(128), channel(196), channel(256)],
        ]
        sa2_out = sum(branch[-1] for branch in sa2_mlps)
        self.sa2 = util.PointNetSetAbstractionMsg(
            128,
            [0.4, 0.8],
            [64, 128],
            sa1_out,
            sa2_mlps,
        )
        sa3_mlp = [channel(256), channel(512), channel(1024)]
        sa3_out = sa3_mlp[-1]
        self.sa3 = util.PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=sa2_out + 3,
            mlp=sa3_mlp,
            group_all=True,
        )
        fp3_mlp = [channel(256), channel(256)]
        self.fp3 = util.PointNetFeaturePropagation(
            in_channel=sa3_out + sa2_out, mlp=fp3_mlp
        )
        fp2_mlp = [channel(256), channel(128)]
        self.fp2 = util.PointNetFeaturePropagation(
            in_channel=fp3_mlp[-1] + sa1_out, mlp=fp2_mlp
        )
        fp1_mlp = [channel(128), channel(128)]
        self.fp1 = util.PointNetFeaturePropagation(
            in_channel=fp2_mlp[-1] + 6, mlp=fp1_mlp
        )
        # Preserve the 512-D official CLIP alignment space even in the
        # parameter-matched small encoder.
        self.conv1 = nn.Conv1d(fp1_mlp[-1], self.out_channels, 1)
        self.bn1 = nn.BatchNorm1d(self.out_channels)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"Expected points [B,N,3], got {tuple(points.shape)}")
        xyz = points.transpose(1, 2).contiguous()
        l0_xyz = xyz
        l0_points = xyz
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(
            l0_xyz,
            l1_xyz,
            torch.cat([l0_xyz, l0_points], dim=1),
            l1_points,
        )
        return self.bn1(self.conv1(l0_points)).transpose(1, 2).float()


class OpenADAdaptedIndependentSigmoid(nn.Module):
    """Four independent OpenAD-style task-executor queries plus feasibility."""

    def __init__(
        self,
        *,
        openad_root: str | Path,
        text_embeddings_path: str | Path,
        hidden_dim: int = 128,
        input_channels: int = 3,
        width_multiplier: float = 1.0,
    ) -> None:
        super().__init__()
        self.point_encoder = OfficialOpenADPN2PointEncoder(
            openad_root=openad_root,
            input_channels=input_channels,
            width_multiplier=width_multiplier,
        )
        embeddings = np.load(Path(text_embeddings_path).resolve(), allow_pickle=False)
        expected = (len(TASKS), len(EXECUTORS), self.point_encoder.out_channels)
        if embeddings.shape != expected:
            raise ValueError(f"Expected CLIP embeddings {expected}, got {embeddings.shape}")
        embeddings_tensor = F.normalize(torch.from_numpy(embeddings).float(), dim=-1)
        self.register_buffer("text_embeddings", embeddings_tensor)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / 0.07))
        self.global_projection = nn.Linear(self.point_encoder.out_channels, int(hidden_dim))
        self.query_projection = nn.Linear(self.point_encoder.out_channels, int(hidden_dim))
        self.feasibility_head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, points: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        point_features = self.point_encoder(points)
        queries = self.text_embeddings[task_id.to(self.text_embeddings.device)]
        normalized_points = F.normalize(point_features, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        mask_logits = scale * torch.einsum("bnc,bec->bne", normalized_points, queries)

        global_features = point_features.max(dim=1).values
        global_tokens = self.global_projection(global_features)
        query_tokens = self.query_projection(queries)
        feasibility_logits = self.feasibility_head(
            torch.tanh(global_tokens[:, None, :] + query_tokens)
        ).squeeze(-1)
        return {
            "mask_logits": mask_logits,
            "feasibility_logits": feasibility_logits,
            "point_features": point_features,
            "query_embeddings": queries,
        }


def build_openad_adapted(config: dict[str, Any]) -> OpenADAdaptedIndependentSigmoid:
    root = Path(str(config.get("dataset_root") or Path(__file__).resolve().parents[2]))

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    return OpenADAdaptedIndependentSigmoid(
        openad_root=resolve(
            str(config.get("openad_root") or "external/baselines/OpenAD")
        ),
        text_embeddings_path=resolve(str(config["text_embeddings_path"])),
        hidden_dim=int(config.get("hidden_dim", 128)),
        input_channels=int(config.get("input_channels", 3)),
        width_multiplier=float(config.get("openad_width_multiplier", 1.0)),
    )
