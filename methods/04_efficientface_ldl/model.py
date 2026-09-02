"""
Models for Method 4 — EfficientFace-style lightweight net + Label Distribution
Learning (LDL).

Two from-scratch, single-channel (grayscale) networks:

* ``LDGTeacher``  — the Label Distribution Generator. A modest, stronger
  ResNet-style CNN trained on the hard labels. Its softmax output is the
  *soft target distribution* used to train the student (faithful to the
  EfficientFace AAAI'21 LDG idea, but using a small from-scratch teacher
  instead of the paper's MS-Celeb-1M-pretrained ResNet-50, so the whole method
  needs no downloads and runs on a MacBook).

* ``EfficientFaceStudent`` — the deployable lightweight net. Depthwise-separable
  residual blocks (cheap) plus a **channel-spatial modulator** (channel +
  spatial attention, the EfficientFace "modulator") after the stages.

Resolution at 48x48 input
-------------------------
Total downsample is kept mild (**16x**, via stem stride-2 + two stride-2 stage
transitions): 48 -> 24 -> 12 -> 6, then global-average-pool. So the pre-GAP
feature map is **6x6** (11M residual at the final stride-2) — the classifier
sees 6x6 spatial detail rather than a collapsed 1-2px map. This is deliberate:
a standard 32x-stride ImageNet stem would shrink 48px to 1.5px and destroy the
brow/eye/mouth detail that separates fear/surprise and angry/sad.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class SeparableConv(nn.Module):
    """Depthwise-separable conv (depthwise 3x3 + pointwise 1x1)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                                   groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pointwise(self.depthwise(x))))


class Modulator(nn.Module):
    """
    EfficientFace-style channel-spatial modulator: a channel gate (like SE)
    followed by a spatial gate. Cheap, and focuses the network on salient
    facial regions / channels.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        self.spatial_conv = nn.Conv2d(2, 1, 7, padding=3, bias=True)

    def forward(self, x):
        ca = torch.sigmoid(
            self.channel_mlp(F.adaptive_avg_pool2d(x, 1))
            + self.channel_mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * ca
        sa = torch.sigmoid(
            self.spatial_conv(torch.cat([x.mean(1, keepdim=True),
                                         x.max(1, keepdim=True).values], dim=1))
        )
        return x * sa


class StudentBlock(nn.Module):
    """Two depthwise-separable convs with a residual projection if needed."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = SeparableConv(in_ch, out_ch, stride=stride)
        self.conv2 = SeparableConv(out_ch, out_ch, stride=1)
        if stride != 1 or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.short = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.short(x)
        out = self.conv2(self.conv1(x))
        return self.act(out + identity)


class BasicBlock(nn.Module):
    """Standard ResNet basic block (used by the teacher CNN)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch))
        else:
            self.short = nn.Identity()

    def forward(self, x):
        identity = self.short(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


# ---------------------------------------------------------------------------
# Student — EfficientFace-style lightweight net (the deployable model)
# ---------------------------------------------------------------------------
class EfficientFaceStudent(nn.Module):
    """
    channels (32, 64, 128, 256), downsample 48->24 (stem stride-2),
    24->12 (stage2 stride-2), 12->6 (stage3 stride-2); stage4 keeps 6x6.
    ~1.1M params, single grayscale channel.
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.3,
                 in_ch: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False),  # 48->24
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(StudentBlock(32, 32), StudentBlock(32, 32))
        self.mod1 = Modulator(32)
        self.stage2 = nn.Sequential(StudentBlock(32, 64, stride=2),      # 24->12
                                    StudentBlock(64, 64))
        self.mod2 = Modulator(64)
        self.stage3 = nn.Sequential(StudentBlock(64, 128, stride=2),     # 12->6
                                    StudentBlock(128, 128))
        self.mod3 = Modulator(128)
        self.stage4 = nn.Sequential(StudentBlock(128, 256), StudentBlock(256, 256))
        self.mod4 = Modulator(256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.mod1(self.stage1(x))
        x = self.mod2(self.stage2(x))
        x = self.mod3(self.stage3(x))
        x = self.mod4(self.stage4(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


# ---------------------------------------------------------------------------
# Teacher — Label Distribution Generator (stronger from-scratch ResNet CNN)
# ---------------------------------------------------------------------------
class LDGTeacher(nn.Module):
    """
    A standard (non-separable) small ResNet CNN. Trained on hard labels; its
    softmax is the soft target distribution for the student. channels
    (64,128,256,512), same mild 16x downsample (final map 6x6), ~3-4M params.
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.2,
                 in_ch: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=2, padding=1, bias=False),  # 48->24
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.stage2 = nn.Sequential(BasicBlock(64, 128, stride=2),        # 24->12
                                    BasicBlock(128, 128))
        self.stage3 = nn.Sequential(BasicBlock(128, 256, stride=2),       # 12->6
                                    BasicBlock(256, 256))
        self.stage4 = nn.Sequential(BasicBlock(256, 512), BasicBlock(512, 512))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def build_student(num_classes: int = 7, dropout: float = 0.3) -> nn.Module:
    return EfficientFaceStudent(num_classes=num_classes, dropout=dropout)


def build_teacher(num_classes: int = 7, dropout: float = 0.2) -> nn.Module:
    return LDGTeacher(num_classes=num_classes, dropout=dropout)


def feature_map_size(model: nn.Module, size: int = 48) -> None:
    """Print the spatial size of feature maps at each stage (debug helper)."""
    hooks, shapes = [], []

    def hook(mod, inp, out):
        shapes.append(tuple(out.shape[-2:]))

    for m in (model.stem, model.stage1, model.stage2, model.stage3, model.stage4):
        hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.randn(1, 1, size, size))
    for h in hooks:
        h.remove()
    print(f"{model.__class__.__name__} feature-map spatial sizes (input {size}x{size}):",
          shapes, "-> GAP")


if __name__ == "__main__":
    s = build_student()
    t = build_teacher()
    ps = sum(p.numel() for p in s.parameters()) / 1e6
    pt = sum(p.numel() for p in t.parameters()) / 1e6
    print(f"student params: {ps:.2f}M | teacher params: {pt:.2f}M")
    feature_map_size(s)
    feature_map_size(t)
    print("student out:", tuple(s(torch.randn(2, 1, 48, 48)).shape),
          "| teacher out:", tuple(t(torch.randn(2, 1, 48, 48)).shape))
