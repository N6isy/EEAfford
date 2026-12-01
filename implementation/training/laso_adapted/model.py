"""Adapt official LASO's language-guided segmenter to four independent EE queries."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..constants import EXECUTORS, TASKS


class LASOAdapted(nn.Module):
    """One unchanged LASO query path, evaluated independently for four executors.

    LASO emits sigmoid probabilities. They are converted back to logits so the
    repository's BCE/Dice objective and calibrated evaluator remain unchanged.
    Feasibility is predicted from localization-score statistics, avoiding a
    second competing point backbone.
    """

    def __init__(self, official_model: nn.Module, templates: dict[str, str]) -> None:
        super().__init__()
        self.official_model = official_model
        self.templates = templates
        self.feasibility_head = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, points: torch.Tensor, task_id: torch.Tensor) -> dict[str, torch.Tensor]:
        xyz = points[..., :3].transpose(1, 2).contiguous()
        outputs = []
        for executor in EXECUTORS:
            texts = [self.templates[executor].format(task=TASKS[int(i)]) for i in task_id]
            probability = self.official_model(texts, xyz).clamp(1e-6, 1 - 1e-6)
            if probability.ndim == 3 and probability.shape[1] == 1:
                probability = probability[:, 0]
            outputs.append(torch.logit(probability))
        mask_logits = torch.stack(outputs, dim=-1)
        stats = torch.stack(
            [mask_logits.mean(1), mask_logits.amax(1), torch.logsumexp(mask_logits, 1) - torch.log(torch.tensor(mask_logits.shape[1], device=mask_logits.device))],
            dim=-1,
        )
        return {"mask_logits": mask_logits, "feasibility_logits": self.feasibility_head(stats).squeeze(-1)}


def build_laso_adapted(config: dict[str, Any]) -> LASOAdapted:
    root = Path(str(config.get("laso_root") or "external/baselines/LASO"))
    if not root.is_absolute():
        root = Path(str(config.get("dataset_root") or Path.cwd())) / root
    root = root.resolve()
    if not (root / "model/PointRefer.py").exists():
        raise FileNotFoundError(f"Official LASO checkout not found: {root}")
    sys.path.insert(0, str(root))
    try:
        pointrefer = importlib.import_module("model.PointRefer")
    finally:
        sys.path.pop(0)
    official = pointrefer.PointRefer(
        normal_channel=False,
        N_p=int(config.get("laso_N_p", 64)),
        emb_dim=int(config.get("laso_emb_dim", 512)),
        proj_dim=int(config.get("laso_proj_dim", 512)),
        num_heads=int(config.get("laso_num_heads", 4)),
        N_raw=int(config.get("sample_size", 2048)),
        num_affordance=1,
        freeze_text_encoder=bool(config.get("laso_freeze_text_encoder", False)),
        text_encoder_type=str(config.get("laso_text_encoder", "roberta-base")),
        n_groups=int(config.get("laso_n_groups", 40)),
    )
    # LASO was released against Transformers 4.x. Transformers 5 removed the
    # public batch_encode_plus alias, while the tokenizer call API is equivalent
    # for the arguments used by PointRefer.forward_text.
    if not hasattr(official.tokenizer, "batch_encode_plus"):
        tokenizer = official.tokenizer

        def batch_encode_plus(texts, **kwargs):
            return tokenizer(texts, **kwargs)

        official.tokenizer.batch_encode_plus = batch_encode_plus
    templates = config.get("laso_query_templates") or {
        "gripper": "use a parallel-jaw gripper to {task} the object",
        "suction": "use a suction cup to {task} the object",
        "hook": "use a hook to {task} the object",
        "dexterous_hand": "use a dexterous hand to {task} the object",
    }
    return LASOAdapted(official, templates)
