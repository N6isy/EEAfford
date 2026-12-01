#!/usr/bin/env python3
"""Core validation-calibration operations used by the EECF-Net ensemble."""

from __future__ import annotations

import numpy as np


SEEDS = (2026, 2027, 2028)
TASKS = ("lift", "open", "pull", "press", "push")
EXECUTORS = ("gripper", "suction", "hook", "dexterous_hand")
RETAINED = {
    ("lift", "gripper"), ("lift", "suction"), ("lift", "hook"), ("lift", "dexterous_hand"),
    ("open", "gripper"), ("open", "suction"), ("open", "hook"), ("open", "dexterous_hand"),
    ("pull", "gripper"), ("pull", "suction"), ("pull", "hook"), ("pull", "dexterous_hand"),
    ("press", "suction"), ("press", "dexterous_hand"),
    ("push", "suction"), ("push", "dexterous_hand"),
}
MASK_GRID = np.linspace(0.01, 0.99, 99, dtype=np.float64)


def ensemble_logits(per_seed_logits: list[np.ndarray]) -> np.ndarray:
    """Average predictions before any thresholding or metric computation."""
    if len(per_seed_logits) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seed predictions")
    shapes = {array.shape for array in per_seed_logits}
    if len(shapes) != 1:
        raise ValueError(f"inconsistent prediction shapes: {shapes}")
    return np.mean(np.stack(per_seed_logits, axis=0), axis=0)


def pooled_iou(probability: np.ndarray, target: np.ndarray, threshold: float) -> float:
    prediction = probability >= threshold
    intersection = np.logical_and(prediction, target).sum()
    union = np.logical_or(prediction, target).sum()
    return float(intersection / max(int(union), 1))


def calibrate_mask_threshold(probability: np.ndarray, target: np.ndarray) -> float:
    """Select one retained-cell threshold on validation data only."""
    scores = np.asarray([pooled_iou(probability, target, t) for t in MASK_GRID])
    best = float(scores.max())
    candidates = MASK_GRID[np.isclose(scores, best, atol=1e-12, rtol=0)]
    return float(min(candidates, key=lambda value: abs(float(value) - 0.5)))


def binary_f1(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    tp = np.count_nonzero(prediction & target)
    fp = np.count_nonzero(prediction & ~target)
    fn = np.count_nonzero(~prediction & target)
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def calibrate_feasibility_threshold(score: np.ndarray, target: np.ndarray) -> float:
    """Select one end-effector threshold by validation F1."""
    values = np.unique(score.astype(np.float64))
    candidates = np.unique(
        np.concatenate(([max(0.0, values[0] - 1e-9)], values, [min(1.0, values[-1] + 1e-9)]))
    )
    scored = [(binary_f1(score >= value, target), float(value)) for value in candidates]
    best = max(item[0] for item in scored)
    return min(
        (item[1] for item in scored if abs(item[0] - best) <= 1e-12),
        key=lambda value: abs(value - 0.5),
    )
