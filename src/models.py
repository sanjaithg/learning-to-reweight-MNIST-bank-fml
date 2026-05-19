"""Network architectures.

LeNet for 28x28 images (MNIST).
MLP for tabular data, with configurable hidden dims and dropout for Optuna tuning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
    """Classic LeNet-5 for 28x28 single-channel images."""
    def __init__(self, num_classes: int = 2, in_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class MLP(nn.Module):
    """Configurable MLP for tabular data.

    Default 128 → 64 → 32 with optional dropout. The hidden dims and dropout
    are Optuna-tunable from outside.
    """
    def __init__(self, in_dim: int, num_classes: int,
                 h1: int = 128, h2: int = 64, h3: int = 32,
                 dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, h3),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h3, num_classes),
        )

    def forward(self, x):
        return self.net(x)
