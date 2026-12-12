"""PyTorch model definition for CardioGuard AI."""

from __future__ import annotations

import torch
from torch import nn


class CardioGuardNet(nn.Module):
    """Compact four-hidden-layer binary classifier for 12 clinical features."""

    def __init__(self, input_dim: int = 12) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 48),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def build_model(input_dim: int = 12) -> CardioGuardNet:
    return CardioGuardNet(input_dim=input_dim)

