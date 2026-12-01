"""Lightweight PointNet-style point MLP backbone."""

from __future__ import annotations

import torch
from torch import nn


class PointNetMLPBackbone(nn.Module):
    """Encode each point independently and keep point resolution unchanged."""

    def __init__(self, *, input_channels: int = 3, hidden_dim: int = 128) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.out_channels = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3:
            raise ValueError(f"points must have shape [B,N,C], got {tuple(points.shape)}.")
        if points.shape[-1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {points.shape[-1]}."
            )
        return self.net(points)
