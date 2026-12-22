"""A small residual 1D convolutional network for 12-lead ECGs."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two convolutions plus a shortcut, which makes deeper networks easier to train.

    The first convolution and the shortcut use stride 2, halving the signal's length.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel: int = 7):
        super().__init__()
        padding = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel, 2, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel, 1, padding, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        # A 1x1 convolution so the shortcut's shape matches the body's output.
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, 2, bias=False),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.shortcut(x))


class ECGNet(nn.Module):
    """(n, 12, 1000) signals in millivolts -> (n, 5) logits, one per superclass.

    The per-lead mean and standard deviation are stored in the model, so a saved model
    normalises new input the same way as during training.
    """

    def __init__(self, lead_mean: torch.Tensor, lead_std: torch.Tensor, n_classes: int = 5):
        super().__init__()
        self.register_buffer("lead_mean", lead_mean.float().reshape(1, -1, 1))
        self.register_buffer("lead_std", lead_std.float().reshape(1, -1, 1))
        self.features = nn.Sequential(
            # A wider first filter (150 ms) covers a whole QRS complex.
            nn.Conv1d(12, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
            ResidualBlock(128, 128),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.lead_mean) / self.lead_std
        # Averaging over time: a finding counts wherever in the 10 seconds it occurs.
        return self.head(self.features(x).mean(dim=-1))
