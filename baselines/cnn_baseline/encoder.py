"""Small raw-pixel CNN encoder for preprocessed frame stacks."""

from __future__ import annotations

import torch
from torch import nn


class CNNEncoder(nn.Module):
    """Encode preprocessed raw-pixel frame stacks into a state vector.

    Input tensors are shaped ``(batch, C, 84, 84)`` where C is the configured
    grayscale frame stack length. The encoder normalizes uint8 pixels to
    [0, 1] internally and applies no object/keypoint preprocessing.
    """

    def __init__(self, input_channels: int = 4, state_dim: int = 256, input_size: int = 84):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_size, input_size)
            flat_dim = int(self.conv(dummy).flatten(1).shape[1])
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, state_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        elif x.max().detach() > 1.0:
            x = x.float() / 255.0
        else:
            x = x.float()
        return self.fc(self.conv(x))
