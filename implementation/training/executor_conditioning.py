"""Executor attribute conditioning heads for Multi-EE affordance models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .constants import EXECUTORS, TASKS


ID_MODES = {"learnable_id", "one_hot_id", "id_attr", "id_attr_film", "id_attr_crossattn"}
ATTR_MODES = {"attr_only", "mechanism_query", "id_attr", "id_attr_film", "id_attr_crossattn"}
SUPPORTED_EXECUTOR_CONDITION_MODES = ID_MODES | ATTR_MODES


def _resolve_path(path: str | Path, *, dataset_root: str | Path | None = None) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    candidates = []
    if dataset_root:
        candidates.append(Path(dataset_root) / value)
    candidates.append(Path.cwd() / value)
    candidates.append(Path(__file__).resolve().parents[1] / value)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _load_specs(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    executors = payload.get("executors", payload) if isinstance(payload, dict) else None
    if not isinstance(executors, dict):
        raise ValueError(f"Executor specs must be a JSON object: {path}")
    missing = [executor for executor in EXECUTORS if executor not in executors]
    if missing:
        raise ValueError(f"Executor specs missing executors {missing}: {path}")
    return {executor: dict(executors[executor]) for executor in EXECUTORS}


def encode_executor_specs(specs: dict[str, dict[str, Any]]) -> tuple[torch.Tensor, list[str]]:
    keys = sorted({key for executor in EXECUTORS for key in specs[executor]})
    category_values: dict[str, list[str]] = {}
    numeric_keys: list[str] = []
    for key in keys:
        values = [specs[executor].get(key) for executor in EXECUTORS]
        if any(isinstance(value, str) for value in values):
            category_values[key] = sorted({str(value) for value in values})
        else:
            numeric_keys.append(key)

    names: list[str] = []
    rows: list[list[float]] = []
    for executor in EXECUTORS:
        spec = specs[executor]
        row: list[float] = []
        for key in numeric_keys:
            value = spec.get(key, 0.0)
            row.append(float(value))
            if executor == EXECUTORS[0]:
                names.append(key)
        for key in sorted(category_values):
            value = str(spec.get(key))
            for category in category_values[key]:
                row.append(1.0 if value == category else 0.0)
                if executor == EXECUTORS[0]:
                    names.append(f"{key}={category}")
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32), names


class ExecutorConditionEncoder(nn.Module):
    """Encode executor identity and/or executor attributes into query vectors."""

    def __init__(
        self,
        *,
        mode: str = "learnable_id",
        output_dim: int = 128,
        id_dim: int = 64,
        attr_dim: int = 64,
        specs_path: str | Path | None = None,
        dataset_root: str | Path | None = None,
        attr_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode or "learnable_id")
        if self.mode not in SUPPORTED_EXECUTOR_CONDITION_MODES:
            raise ValueError(
                "executor_condition_mode must be one of "
                f"{sorted(SUPPORTED_EXECUTOR_CONDITION_MODES)}, got {self.mode!r}."
            )
        self.output_dim = int(output_dim)
        self.id_dim = int(id_dim)
        self.attr_dim = int(attr_dim)
        self.attr_dropout = float(attr_dropout)
        self.register_buffer("executor_ids", torch.arange(len(EXECUTORS), dtype=torch.long))

        if self.mode in {"learnable_id", "id_attr", "id_attr_film", "id_attr_crossattn"}:
            self.id_embedding = nn.Embedding(len(EXECUTORS), self.id_dim)
            id_output_dim = self.id_dim
        elif self.mode == "one_hot_id":
            self.id_embedding = None
            self.id_projection = nn.Linear(len(EXECUTORS), self.id_dim)
            self.register_buffer("executor_one_hot", torch.eye(len(EXECUTORS), dtype=torch.float32))
            id_output_dim = self.id_dim
        else:
            self.id_embedding = None
            id_output_dim = 0

        if self.mode in ATTR_MODES:
            if specs_path is None:
                raise ValueError(f"executor_specs_path is required for mode {self.mode!r}.")
            resolved_specs = _resolve_path(specs_path, dataset_root=dataset_root)
            specs = _load_specs(resolved_specs)
            attr_matrix, attr_names = encode_executor_specs(specs)
            self.specs_path = resolved_specs.as_posix()
            self.attr_names = attr_names
            self.register_buffer("executor_attr", attr_matrix)
            self.attr_mlp = nn.Sequential(
                nn.Linear(attr_matrix.shape[1], self.attr_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.attr_dim, self.attr_dim),
                nn.ReLU(inplace=True),
            )
            attr_output_dim = self.attr_dim
        else:
            self.specs_path = ""
            self.attr_names = []
            self.register_buffer("executor_attr", torch.zeros(len(EXECUTORS), 0, dtype=torch.float32))
            self.attr_mlp = None
            attr_output_dim = 0

        input_dim = id_output_dim + attr_output_dim
        if input_dim <= 0:
            raise ValueError(f"Mode {self.mode!r} produced no executor condition features.")
        self.output_projection = nn.Linear(input_dim, self.output_dim)

    def attribute_values(self) -> torch.Tensor:
        return self.executor_attr

    def forward(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.mode in {"learnable_id", "id_attr", "id_attr_film", "id_attr_crossattn"}:
            parts.append(self.id_embedding(self.executor_ids))
        elif self.mode == "one_hot_id":
            parts.append(self.id_projection(self.executor_one_hot))
        if self.mode in ATTR_MODES:
            if self.attr_mlp is None:
                raise RuntimeError("attr_mlp is not initialized.")
            attr_features = self.attr_mlp(self.executor_attr)
            if self.training and self.attr_dropout > 0:
                attr_features = F.dropout(attr_features, p=self.attr_dropout, training=True)
            parts.append(attr_features)
        return self.output_projection(torch.cat(parts, dim=-1))


class ExecutorAttributeFiLM(nn.Module):
    """Apply executor-wise FiLM modulation to point features."""

    def __init__(self, *, attr_dim: int, feature_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = int(hidden_dim or max(feature_dim, 32))
        self.mlp = nn.Sequential(
            nn.Linear(int(attr_dim), hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, int(feature_dim) * 2),
        )
        last = self.mlp[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, point_features: torch.Tensor, executor_attr: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.mlp(executor_attr).view(executor_attr.shape[0], 2, point_features.shape[-1])
        gamma = gamma_beta[:, 0, :]
        beta = gamma_beta[:, 1, :]
        return point_features[:, None, :, :] * (1.0 + gamma[None, :, None, :]) + beta[None, :, None, :]


class ExecutorRelationGraph(nn.Module):
    """Message passing over executor queries.

    The graph lets executor-specific queries exchange information before mask
    decoding. This is deliberately small because only four executors are used,
    but it gives the model a trainable place to capture relations such as
    gripper/hand overlap and hook/suction incompatibility.
    """

    def __init__(self, *, hidden_dim: int, heads: int = 4, layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        head_count = max(1, int(heads))
        if int(hidden_dim) % head_count != 0:
            head_count = 1
        for _ in range(max(1, int(layers))):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "attention": nn.MultiheadAttention(int(hidden_dim), head_count, batch_first=True),
                        "norm_attention": nn.LayerNorm(int(hidden_dim)),
                        "ffn": nn.Sequential(
                            nn.Linear(int(hidden_dim), int(hidden_dim) * 2),
                            nn.ReLU(inplace=True),
                            nn.Linear(int(hidden_dim) * 2, int(hidden_dim)),
                        ),
                        "norm_ffn": nn.LayerNorm(int(hidden_dim)),
                    }
                )
            )

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            attended, _ = layer["attention"](queries, queries, queries, need_weights=False)
            queries = layer["norm_attention"](queries + attended)
            queries = layer["norm_ffn"](queries + layer["ffn"](queries))
        return queries


class TaskExecutorConditionHead(nn.Module):
    """Task-conditioned, executor-conditioned point mask and feasibility head."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_dim: int = 128,
        task_dim: int = 64,
        executor_dim: int = 64,
        executor_attr_dim: int = 64,
        executor_condition_mode: str = "learnable_id",
        executor_specs_path: str | Path | None = None,
        dataset_root: str | Path | None = None,
        cross_attention_heads: int = 4,
        use_point_cross_attention: bool = False,
        use_executor_relation_graph: bool = False,
        executor_relation_graph_layers: int = 1,
        feasibility_mask_coupling: str = "",
        feasibility_gate_strength: float = 1.0,
        executor_attribute_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.executor_condition_mode = str(executor_condition_mode or "learnable_id")
        self.feasibility_mask_coupling = str(feasibility_mask_coupling or "").strip().lower()
        self.feasibility_gate_strength = float(feasibility_gate_strength)
        self.task_embedding = nn.Embedding(len(TASKS), int(task_dim))
        self.task_query = nn.Linear(int(task_dim), self.hidden_dim)
        self.condition_encoder = ExecutorConditionEncoder(
            mode=self.executor_condition_mode,
            output_dim=self.hidden_dim,
            id_dim=int(executor_dim),
            attr_dim=int(executor_attr_dim),
            specs_path=executor_specs_path,
            dataset_root=dataset_root,
            attr_dropout=float(executor_attribute_dropout),
        )
        self.point_projection = nn.Linear(int(point_feature_dim), self.hidden_dim)
        self.global_projection = nn.Linear(int(point_feature_dim), self.hidden_dim)
        self.mask_bias = nn.Parameter(torch.zeros(len(EXECUTORS)))
        self.feasibility_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, 1),
        )
        if self.executor_condition_mode == "id_attr_film":
            attr_dim = self.condition_encoder.attribute_values().shape[-1]
            self.film = ExecutorAttributeFiLM(attr_dim=attr_dim, feature_dim=self.hidden_dim)
        else:
            self.film = None
        if self.executor_condition_mode == "id_attr_crossattn" or bool(use_point_cross_attention):
            heads = max(1, int(cross_attention_heads))
            if self.hidden_dim % heads != 0:
                heads = 1
            self.cross_attention = nn.MultiheadAttention(self.hidden_dim, heads, batch_first=True)
        else:
            self.cross_attention = None
        if bool(use_executor_relation_graph):
            self.executor_relation_graph = ExecutorRelationGraph(
                hidden_dim=self.hidden_dim,
                heads=int(cross_attention_heads),
                layers=int(executor_relation_graph_layers),
            )
        else:
            self.executor_relation_graph = None

    def forward(self, point_features: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        global_input = point_features.max(dim=1).values
        global_features = self.global_projection(global_input)
        task_features = self.task_query(self.task_embedding(task_id))
        executor_features = self.condition_encoder()
        queries = torch.tanh(task_features[:, None, :] + executor_features[None, :, :])
        mask_features = torch.tanh(self.point_projection(point_features) + global_features[:, None, :])

        if self.cross_attention is not None:
            attended, _ = self.cross_attention(queries, mask_features, mask_features, need_weights=False)
            queries = torch.tanh(queries + attended)

        if self.executor_relation_graph is not None:
            queries = self.executor_relation_graph(queries)

        feasibility_features = torch.cat(
            [
                global_features[:, None, :].expand(-1, len(EXECUTORS), -1),
                queries,
            ],
            dim=-1,
        )
        feasibility_logits = self.feasibility_head(feasibility_features).squeeze(-1)

        if self.film is not None:
            film_features = torch.tanh(self.film(mask_features, self.condition_encoder.attribute_values()))
            mask_logits_executor_first = torch.einsum("benh,beh->ben", film_features, queries)
            mask_logits = mask_logits_executor_first.transpose(1, 2) / (self.hidden_dim**0.5)
        else:
            mask_logits = torch.einsum("bnh,beh->bne", mask_features, queries) / (self.hidden_dim**0.5)
        mask_logits = mask_logits + self.mask_bias

        if self.feasibility_mask_coupling in {"soft", "soft_gate", "logit"}:
            feasibility_prob = torch.sigmoid(feasibility_logits).clamp(1e-4, 1.0)
            mask_logits = mask_logits + self.feasibility_gate_strength * torch.log(feasibility_prob[:, None, :])
        return {"mask_logits": mask_logits, "feasibility_logits": feasibility_logits}
