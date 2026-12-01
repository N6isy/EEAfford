"""Metrics that expose the effect of counterfactual executor ranking."""

from __future__ import annotations

import torch

from ..metrics import MetricAccumulator


class Phase1MetricAccumulator:
    def __init__(self, **base_metric_kwargs) -> None:
        self.base = MetricAccumulator(**base_metric_kwargs)
        self.pair_count = 0
        self.pair_correct = 0
        self.margin_sum = 0.0
        self.positive_score_sum = 0.0
        self.positive_count = 0
        self.negative_score_sum = 0.0
        self.negative_count = 0

    def update(
        self,
        outputs: dict[str, torch.Tensor],
        masks: torch.Tensor,
        feasibility: torch.Tensor,
        channel_supervision: torch.Tensor,
        task_id: torch.Tensor,
    ) -> None:
        mask_logits = outputs["mask_logits"]
        feasibility_logits = outputs["feasibility_logits"]
        self.base.update(
            mask_logits,
            masks,
            feasibility_logits,
            feasibility,
            channel_supervision,
            task_id,
        )
        supervised = channel_supervision >= 0.5
        positive = supervised & (feasibility >= 0.5)
        negative = supervised & (feasibility < 0.5)
        pair_mask = positive[:, :, None] & negative[:, None, :]
        differences = feasibility_logits[:, :, None] - feasibility_logits[:, None, :]
        selected = differences[pair_mask]
        self.pair_count += int(selected.numel())
        if selected.numel():
            self.pair_correct += int((selected > 0).sum().detach().cpu())
            self.margin_sum += float(selected.sum().detach().cpu())
        positive_scores = feasibility_logits[positive]
        negative_scores = feasibility_logits[negative]
        self.positive_count += int(positive_scores.numel())
        self.negative_count += int(negative_scores.numel())
        if positive_scores.numel():
            self.positive_score_sum += float(positive_scores.sum().detach().cpu())
        if negative_scores.numel():
            self.negative_score_sum += float(negative_scores.sum().detach().cpu())

    def compute(self) -> dict[str, object]:
        result = self.base.compute()
        result.update(
            {
                "counterfactual_pair_accuracy": self.pair_correct / max(self.pair_count, 1),
                "counterfactual_logit_margin": self.margin_sum / max(self.pair_count, 1),
                "mean_feasible_logit": self.positive_score_sum / max(self.positive_count, 1),
                "mean_infeasible_logit": self.negative_score_sum / max(self.negative_count, 1),
                "counterfactual_pair_count": self.pair_count,
            }
        )
        return result
