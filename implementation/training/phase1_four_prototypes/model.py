"""Phase-1 model: morphology tokens, shared compatibility and LSE presence."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..backbones import PointNetMLPBackbone, PointNeXtBackbone
from ..constants import EXECUTORS, TASKS


TOKEN_MODES = {"executor_id", "morphology", "shared"}
TASK_MODES = {"task", "none"}
DECODER_MODES = {"query_dot", "shared_compatibility", "factorized_residual"}
FEASIBILITY_MODES = {"global_mlp", "logsumexp", "mask_presence"}
QUERY_MODES = {
    "factorized_learned",
    "frozen_clip_pair",
    "decoupled_clip_physical",
}


def _resolve_path(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    root = Path(str(config.get("dataset_root") or Path(__file__).resolve().parents[2]))
    candidates = [Path.cwd() / path, root / path, Path(__file__).resolve().parents[2] / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_morphology_prototypes(path: str | Path) -> tuple[torch.Tensor, list[str]]:
    resolved = Path(path)
    with resolved.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    names = payload.get("feature_names")
    executors = payload.get("executors")
    if not isinstance(names, list) or not names:
        raise ValueError(f"Missing feature_names in morphology spec: {resolved}")
    if not isinstance(executors, dict):
        raise ValueError(f"Missing executors in morphology spec: {resolved}")
    forbidden = {
        "can_press",
        "can_pull",
        "can_lift",
        "requires_flatness",
        "requires_edge_or_thin_part",
    }
    leaked = forbidden.intersection(str(name) for name in names)
    if leaked:
        raise ValueError(f"Task-answer leakage in morphology features: {sorted(leaked)}")
    rows: list[list[float]] = []
    for executor in EXECUTORS:
        entry = executors.get(executor)
        if not isinstance(entry, dict) or not isinstance(entry.get("vector"), list):
            raise ValueError(f"Missing vector for executor {executor!r}: {resolved}")
        vector = [float(value) for value in entry["vector"]]
        if len(vector) != len(names):
            raise ValueError(
                f"Executor {executor!r} has {len(vector)} values; expected {len(names)}."
            )
        if any(value < 0.0 or value > 1.0 for value in vector):
            raise ValueError(f"Executor {executor!r} has morphology values outside [0, 1].")
        rows.append(vector)
    return torch.tensor(rows, dtype=torch.float32), [str(name) for name in names]


class PrototypeTokenEncoder(nn.Module):
    """Encode either morphology or a parameter-matched padded executor ID."""

    def __init__(
        self,
        *,
        mode: str,
        prototype_path: str | Path,
        hidden_dim: int,
        token_mlp_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        if self.mode not in TOKEN_MODES:
            raise ValueError(f"token_mode must be one of {sorted(TOKEN_MODES)}, got {mode!r}.")
        morphology, names = load_morphology_prototypes(prototype_path)
        if morphology.shape[1] < len(EXECUTORS):
            raise ValueError("Morphology width must fit the four-dimensional ID control.")
        if self.mode == "morphology":
            raw_tokens = morphology
        elif self.mode == "executor_id":
            raw_tokens = torch.zeros_like(morphology)
            raw_tokens[:, : len(EXECUTORS)] = torch.eye(len(EXECUTORS), dtype=torch.float32)
        else:
            # Parameter-matched executor-blind control: every executor receives
            # exactly the same token, so the shared decoder cannot distinguish
            # executor identity.
            raw_tokens = torch.zeros_like(morphology)
        self.feature_names = names
        self.prototype_path = str(Path(prototype_path).resolve())
        self.register_buffer("raw_tokens", raw_tokens)
        self.encoder = nn.Sequential(
            nn.LayerNorm(raw_tokens.shape[1]),
            nn.Linear(raw_tokens.shape[1], int(token_mlp_dim)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(token_mlp_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
        )

    def forward(self) -> torch.Tensor:
        return self.encoder(self.raw_tokens)


class Phase1FourPrototypeHead(nn.Module):
    """Task/morphology-conditioned decoder shared across all executors."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        prototype_path: str | Path,
        hidden_dim: int = 128,
        task_dim: int = 64,
        token_mlp_dim: int = 64,
        token_mode: str = "morphology",
        task_mode: str = "task",
        query_mode: str = "factorized_learned",
        clip_query_path: str | Path | None = None,
        clip_query_rank: int = 32,
        decoder_mode: str = "shared_compatibility",
        feasibility_mode: str = "logsumexp",
        token_dropout: float = 0.0,
        lse_temperature: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.token_mode = str(token_mode)
        self.task_mode = str(task_mode)
        self.query_mode = str(query_mode)
        self.decoder_mode = str(decoder_mode)
        self.feasibility_mode = str(feasibility_mode)
        self.lse_temperature = float(lse_temperature)
        if self.decoder_mode not in DECODER_MODES:
            raise ValueError(f"decoder_mode must be one of {sorted(DECODER_MODES)}.")
        if self.feasibility_mode not in FEASIBILITY_MODES:
            raise ValueError(f"feasibility_mode must be one of {sorted(FEASIBILITY_MODES)}.")
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"task_mode must be one of {sorted(TASK_MODES)}.")
        if self.query_mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {sorted(QUERY_MODES)}.")
        if self.lse_temperature <= 0:
            raise ValueError("lse_temperature must be positive.")

        uses_physical_query = self.query_mode in {
            "factorized_learned",
            "decoupled_clip_physical",
        }
        uses_clip_query = self.query_mode in {
            "frozen_clip_pair",
            "decoupled_clip_physical",
        }
        if uses_physical_query:
            self.token_encoder = PrototypeTokenEncoder(
                mode=self.token_mode,
                prototype_path=prototype_path,
                hidden_dim=self.hidden_dim,
                token_mlp_dim=int(token_mlp_dim),
                dropout=float(token_dropout),
            )
            self.task_embedding = nn.Embedding(len(TASKS), int(task_dim))
            self.task_projection = nn.Sequential(
                nn.Linear(int(task_dim), self.hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(self.hidden_dim),
            )
        else:
            self.token_encoder = None
            self.task_embedding = None
            self.task_projection = None

        if uses_clip_query:
            if clip_query_path is None:
                raise ValueError(
                    "clip_query_path is required for frozen_clip_pair queries."
                )
            embeddings = np.load(
                Path(clip_query_path).resolve(), allow_pickle=False
            )
            expected = (len(TASKS), len(EXECUTORS), 512)
            if embeddings.shape != expected:
                raise ValueError(
                    f"Expected frozen CLIP queries {expected}, got {embeddings.shape}."
                )
            self.register_buffer(
                "clip_query_embeddings",
                F.normalize(
                    torch.from_numpy(embeddings).float(), dim=-1
                ),
            )
            rank = int(clip_query_rank)
            if rank <= 0:
                raise ValueError("clip_query_rank must be positive.")
            self.clip_query_projection = nn.Sequential(
                nn.Linear(512, rank, bias=False),
                nn.SiLU(),
                nn.Linear(rank, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
            )
        else:
            self.clip_query_projection = None
            self.register_buffer("clip_query_embeddings", None)
        self.query_norm = nn.LayerNorm(self.hidden_dim)
        self.clip_query_norm = (
            nn.LayerNorm(self.hidden_dim)
            if self.query_mode == "decoupled_clip_physical"
            else None
        )
        self.point_projection = nn.Sequential(
            nn.Linear(int(point_feature_dim), self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        if self.decoder_mode in {"shared_compatibility", "factorized_residual"}:
            self.query_point_adapter = None
            self.query_point_gate = None
            self.interaction_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.compatibility_norm = nn.LayerNorm(self.hidden_dim)
            self.compatibility_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            if self.decoder_mode == "factorized_residual":
                # The zero-initialized gate makes a warm-started model exactly
                # equivalent to the original compatibility decoder at step 0.
                # Training can then introduce direct first-order query/point
                # alignment only where the higher-order decoder needs it.
                self.alignment_gate = nn.Linear(self.hidden_dim, 1)
                nn.init.zeros_(self.alignment_gate.weight)
                nn.init.zeros_(self.alignment_gate.bias)
            else:
                self.alignment_gate = None
        else:
            # Match the shared field's parameter budget without allowing a
            # point-executor multiplicative interaction in the control arm.
            self.query_point_adapter = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.query_point_gate = nn.Linear(self.hidden_dim, 1)
            self.interaction_projection = None
            self.compatibility_norm = None
            self.compatibility_head = None
            self.alignment_gate = None
        self.mask_bias = nn.Parameter(torch.zeros(1))

        if self.feasibility_mode == "global_mlp":
            self.global_projection = nn.Linear(int(point_feature_dim), self.hidden_dim)
            self.feasibility_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            self.lse_scale_raw = None
            self.lse_bias = None
        elif self.feasibility_mode == "logsumexp":
            self.global_projection = None
            self.feasibility_head = None
            self.lse_scale_raw = nn.Parameter(torch.tensor(0.54132485))
            self.lse_bias = nn.Parameter(torch.zeros(1))
        else:
            # No independently supervised feasibility branch. Presence is read
            # directly from the strongest point logit.
            self.global_projection = None
            self.feasibility_head = None
            self.lse_scale_raw = None
            self.lse_bias = None

    def _decode_masks(self, point_tokens: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        if self.decoder_mode == "query_dot":
            adapted = point_tokens + self.query_point_adapter(point_tokens)
            gate = 0.5 + torch.sigmoid(self.query_point_gate(adapted))
            logits = torch.einsum("bnh,beh->bne", adapted, queries) * gate
            return logits / math.sqrt(self.hidden_dim) + self.mask_bias
        interaction = point_tokens[:, :, None, :] * queries[:, None, :, :]
        hidden = (
            point_tokens[:, :, None, :]
            + queries[:, None, :, :]
            + self.interaction_projection(interaction)
        )
        hidden = self.compatibility_norm(hidden)
        compatibility = self.compatibility_head(hidden).squeeze(-1)
        if self.decoder_mode == "factorized_residual":
            alignment = torch.einsum(
                "bnh,beh->bne", point_tokens, queries
            ) / math.sqrt(self.hidden_dim)
            residual_gate = torch.tanh(self.alignment_gate(hidden).squeeze(-1))
            compatibility = compatibility + residual_gate * alignment
        return compatibility + self.mask_bias

    def _logsumexp_presence(self, mask_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        point_count = mask_logits.shape[1]
        tau = self.lse_temperature
        evidence = tau * torch.logsumexp(mask_logits / tau, dim=1) - tau * math.log(point_count)
        scale = F.softplus(self.lse_scale_raw)
        return scale * evidence + self.lse_bias, evidence

    def forward(self, point_features: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        point_tokens = self.point_projection(point_features)
        physical_queries = None
        executor_tokens = None
        if self.query_mode in {
            "factorized_learned",
            "decoupled_clip_physical",
        }:
            task_tokens = self.task_projection(self.task_embedding(task_id))
            if self.task_mode == "none":
                task_tokens = torch.zeros_like(task_tokens)
            executor_tokens = self.token_encoder()
            physical_queries = self.query_norm(
                task_tokens[:, None, :] + executor_tokens[None, :, :]
            )

        if self.query_mode in {
            "frozen_clip_pair",
            "decoupled_clip_physical",
        }:
            frozen_queries = self.clip_query_embeddings[
                task_id.to(self.clip_query_embeddings.device)
            ]
            projected_clip_queries = self.clip_query_projection(frozen_queries)
            mask_queries = (
                self.clip_query_norm(projected_clip_queries)
                if self.clip_query_norm is not None
                else self.query_norm(projected_clip_queries)
            )
            if executor_tokens is None:
                executor_tokens = mask_queries.mean(dim=0)
        else:
            mask_queries = physical_queries
        feasibility_queries = (
            physical_queries
            if self.query_mode == "decoupled_clip_physical"
            else mask_queries
        )
        mask_logits = self._decode_masks(point_tokens, mask_queries)

        if self.feasibility_mode == "logsumexp":
            feasibility_logits, lse_evidence = self._logsumexp_presence(mask_logits)
        elif self.feasibility_mode == "global_mlp":
            global_tokens = self.global_projection(point_features.max(dim=1).values)
            feasibility_logits = self.feasibility_head(
                torch.tanh(global_tokens[:, None, :] + feasibility_queries)
            ).squeeze(-1)
            lse_evidence = torch.zeros_like(feasibility_logits)
        else:
            feasibility_logits = mask_logits.amax(dim=1)
            lse_evidence = feasibility_logits
        return {
            "mask_logits": mask_logits,
            "compatibility_logits": mask_logits,
            "feasibility_logits": feasibility_logits,
            "lse_evidence": lse_evidence,
            "executor_tokens": executor_tokens,
        }


class Phase1FourPrototypeModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: Phase1FourPrototypeHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, points: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.backbone(points), task_id)


def build_phase1_model(config: dict[str, Any]) -> Phase1FourPrototypeModel:
    backbone_name = str(config.get("backbone") or "pointnext").lower()
    input_channels = int(config.get("input_channels", 3))
    hidden_dim = int(config.get("hidden_dim", 128))
    if backbone_name == "pointnext":
        backbone = PointNeXtBackbone(
            pointnext_root=config.get(
                "pointnext_root",
                "./external/backbones/PointNeXt-master",
            ),
            pointnext_cfg=config.get("pointnext_cfg", "cfgs/shapenetpart/pointnext-s.yaml"),
            input_channels=input_channels,
            width=config.get("pointnext_width"),
            decoder_stages=int(config.get("pointnext_decoder_stages", 4)),
            decoder_layers=int(config.get("pointnext_decoder_layers", 2)),
        )
    elif backbone_name in {"pointnet", "pointnet_mlp"}:
        backbone = PointNetMLPBackbone(input_channels=input_channels, hidden_dim=hidden_dim)
    else:
        raise ValueError(f"Unsupported phase-1 backbone {backbone_name!r}.")

    default_spec = Path(__file__).with_name("executor_prototypes.json")
    prototype_path = _resolve_path(config.get("prototype_path", default_spec), config)
    head = Phase1FourPrototypeHead(
        point_feature_dim=int(getattr(backbone, "out_channels")),
        prototype_path=prototype_path,
        hidden_dim=hidden_dim,
        task_dim=int(config.get("task_dim", 64)),
        token_mlp_dim=int(config.get("token_mlp_dim", 64)),
        token_mode=str(config.get("token_mode", "morphology")),
        task_mode=str(config.get("task_mode", "task")),
        query_mode=str(config.get("query_mode", "factorized_learned")),
        clip_query_path=(
            _resolve_path(config["clip_query_path"], config)
            if config.get("clip_query_path")
            else None
        ),
        clip_query_rank=int(config.get("clip_query_rank", 32)),
        decoder_mode=str(config.get("decoder_mode", "shared_compatibility")),
        feasibility_mode=str(config.get("feasibility_mode", "logsumexp")),
        token_dropout=float(config.get("token_dropout", 0.0)),
        lse_temperature=float(config.get("lse_temperature", 0.25)),
    )
    return Phase1FourPrototypeModel(backbone, head)
