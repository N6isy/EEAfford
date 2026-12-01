"""Losses specific to the isolated phase-1 experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..losses import channel_mean, dice_loss, feasibility_loss, focal_bce


def counterfactual_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    supervision: torch.Tensor,
    *,
    margin: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank feasible executors above infeasible alternatives for the same row."""

    positive = supervision * (targets >= 0.5).to(supervision.dtype)
    negative = supervision * (targets < 0.5).to(supervision.dtype)
    pair_weights = positive[:, :, None] * negative[:, None, :]
    differences = logits[:, :, None] - logits[:, None, :]
    pair_count = pair_weights.sum()
    loss = (F.softplus(float(margin) - differences) * pair_weights).sum() / pair_count.clamp_min(1.0)
    return loss, pair_count


def compute_phase1_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    lambda_dice: float = 1.0,
    lambda_feasibility: float = 0.5,
    lambda_empty_area: float = 0.25,
    lambda_counterfactual: float = 0.0,
    counterfactual_margin: float = 0.5,
    feasibility_positive_weight: list[float] | tuple[float, ...] | None = None,
) -> dict[str, torch.Tensor]:
    supervision = batch["channel_supervision"]
    feasibility_targets = batch["feasibility"]
    feasible_supervision = supervision * (feasibility_targets >= 0.5).to(supervision.dtype)
    empty_supervision = supervision * (feasibility_targets < 0.5).to(supervision.dtype)

    mask_focal = focal_bce(outputs["mask_logits"], batch["masks"], feasible_supervision)
    mask_dice = dice_loss(outputs["mask_logits"], batch["masks"], feasible_supervision)
    mask_empty_area = channel_mean(
        torch.sigmoid(outputs["mask_logits"]).mean(dim=1),
        empty_supervision,
    )
    positive_weight = (
        torch.as_tensor(
            feasibility_positive_weight,
            device=outputs["feasibility_logits"].device,
            dtype=outputs["feasibility_logits"].dtype,
        )
        if feasibility_positive_weight is not None
        else None
    )
    feasibility = feasibility_loss(
        outputs["feasibility_logits"],
        feasibility_targets,
        supervision,
        positive_weight=positive_weight,
    )
    counterfactual, counterfactual_pairs = counterfactual_ranking_loss(
        outputs["feasibility_logits"],
        feasibility_targets,
        supervision,
        margin=float(counterfactual_margin),
    )
    total = (
        mask_focal
        + float(lambda_dice) * mask_dice
        + float(lambda_empty_area) * mask_empty_area
        + float(lambda_feasibility) * feasibility
        + float(lambda_counterfactual) * counterfactual
    )
    return {
        "total": total,
        "mask_focal": mask_focal,
        "mask_dice": mask_dice,
        "mask_empty_area": mask_empty_area,
        "feasibility": feasibility,
        "counterfactual": counterfactual,
        "counterfactual_pairs": counterfactual_pairs.detach(),
    }
