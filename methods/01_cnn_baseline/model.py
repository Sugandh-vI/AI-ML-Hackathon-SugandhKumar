"""
Compact ResNet for 48x48 single-channel FER images (Method 1 baseline).

This is a *from-scratch* (randomly initialised) ResNet-style CNN, so it needs
no pretrained-weight download and trains fast on CPU. Basic residual blocks +
three downsampling stages (48 -> 24 -> 12) + global-average pooling + a
dropout head for 7 classes.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Standard pre-activation-style residual block with two 3x3 convs."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MiniResNet(nn.Module):
    """
    ResNet tuned for tiny inputs.

    channels : channel widths of the three stages
    blocks   : number of BasicBlocks per stage
    dropout  : dropout probability before the classifier
    """

    def __init__(self, channels=(48, 96, 128), blocks=(2, 2, 2),
                 num_classes: int = 7, dropout: float = 0.3, in_ch: int = 1):
        super().__init__()
        # Stem + an early 2x max-pool: 48x48 -> 24x24. FER faces are coarse so
        # high spatial resolution in later layers is unnecessary; pooling early
        # keeps the network fast (important for CPU) with negligible accuracy cost.
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 48 -> 24
        )

        stages = []
        prev = channels[0]
        for c, n_blocks in zip(channels, blocks):
            if c != prev:
                stages.append(Downsample(prev, c))  # halves spatial size (24->12->6)
            for _ in range(n_blocks):
                stages.append(BasicBlock(c))
            prev = c
        self.stages = nn.Sequential(*stages)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(prev, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.global_pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_model(dropout: float = 0.3) -> nn.Module:
    """Default model factory used by train.py / predict.py."""
    return MiniResNet(channels=(48, 96, 128), blocks=(2, 2, 2),
                      num_classes=7, dropout=dropout, in_ch=1)


if __name__ == "__main__":
    net = build_model()
    n = sum(p.numel() for p in net.parameters())
    print(f"MiniResNet parameters: {n/1e6:.2f}M")
    y = net(torch.randn(2, 1, 48, 48))
    print("output shape:", tuple(y.shape))
