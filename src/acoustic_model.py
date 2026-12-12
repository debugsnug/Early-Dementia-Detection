"""Acoustic CNN backbone (SimpleCNN) and temporal token extraction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """3-block 2D CNN over log-mel spectrograms with 4x4 adaptive pooling."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 2)

    def _conv_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        return self.avgpool(x)  # (B, 64, 4, 4) = (B, C, F_bins, T_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.flatten(self._conv_features(x), 1)
        x = F.relu(self.fc1(features))
        x = self.dropout(x)
        return self.fc2(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return flattened 1024-d acoustic feature vector."""
        return torch.flatten(self._conv_features(x), 1)

    def extract_temporal_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, 4, 256) temporal segment tokens from the 4x4 pooled map."""
        feat_map = self._conv_features(x)  # (B, 64, 4, 4)
        return reshape_flat_to_temporal_tokens(torch.flatten(feat_map, 1))


def reshape_flat_to_temporal_tokens(flat_vec: torch.Tensor) -> torch.Tensor:
    """Recover (B, T_a=4, D_a=256) temporal tokens from flattened (B, 1024) SimpleCNN output."""
    b = flat_vec.size(0)
    # SimpleCNN flattens (B, C=64, F=4, T=4) in row-major order.
    feat_map = flat_vec.view(b, 64, 4, 4)
    # Permute to (B, T=4, C=64, F=4) and flatten (C, F) -> 256 dims per time window.
    return feat_map.permute(0, 3, 1, 2).contiguous().view(b, 4, 256)
