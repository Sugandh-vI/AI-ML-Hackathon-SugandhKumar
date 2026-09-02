"""
Model for Method 3 — ResNet backbone + CBAM attention, tuned for FER.

Why this design (grounded in the research report)
-------------------------------------------------
* Plain ResNet18 on FER2013 is ~68%; adding **CBAM** (channel + spatial
  attention) after the residual blocks lifts it to ~72.7-73.7%
  (MDPI Sensors 23/9/4204; ICSMD ResNet18+CBAM = 73.67%). FER is a "where to
  look" problem — the decisive differences (fear/sad vs angry/sad) are small
  local facial regions, and spatial attention focuses there.
* **FER-tuned stem**: the stock ResNet 7x7 stride-2 conv + maxpool throws away
  too much of a 48x48 image. Following the FER literature we replace it with a
  3x3 stride-1 conv and remove the maxpool (keeps 48x48 resolution deeper into
  the network). The 4 residual stages then downsample 48->24->12->6->3.
* Pretrained ImageNet weights are loaded into every layer except the adapted
  stem conv and the new attention/head modules (which are trained from
  scratch) — a good balance of transfer + FER-specific capacity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CBAM — Convolutional Block Attention Module (Woo et al., 2018)
# ---------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True).values
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Channel attention followed by spatial attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ---------------------------------------------------------------------------
# ResNet + CBAM model
# ---------------------------------------------------------------------------
def _stage_channels(backbone) -> list[int]:
    """Robustly read the output channel width of each of the 4 ResNet stages."""
    try:
        info = backbone.feature_info.channels()
        return [int(c) for c in info[-4:]]
    except Exception:
        # Fallback for basic-block ResNets (resnet18/34) / bottleneck variants.
        return [64, 128, 256, 512]


def _mark_new(module: nn.Module) -> None:
    """Flag every parameter of ``module`` as new (random init / high-LR)."""
    for p in module.parameters():
        p.is_new = True


class ResNetCBAM(nn.Module):
    def __init__(self, backbone, channels: list[int], num_classes: int = 7,
                 dropout: float = 0.3, fer_stem: bool = True):
        super().__init__()
        self.bb = backbone
        self.fer_stem = fer_stem
        # CBAM after each of the four residual stages.
        self.cbam1 = CBAM(channels[0])
        self.cbam2 = CBAM(channels[1])
        self.cbam3 = CBAM(channels[2])
        self.cbam4 = CBAM(channels[3])
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[3], num_classes)
        # attention + head are trained from scratch -> higher LR group
        for m in (self.cbam1, self.cbam2, self.cbam3, self.cbam4, self.fc):
            _mark_new(m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.bb
        x = bb.conv1(x)
        x = bb.bn1(x)
        x = bb.act1(x)
        if not self.fer_stem:
            x = bb.maxpool(x)

        x = bb.layer1(x)
        x = self.cbam1(x)
        x = bb.layer2(x)
        x = self.cbam2(x)
        x = bb.layer3(x)
        x = self.cbam3(x)
        x = bb.layer4(x)
        x = self.cbam4(x)

        x = self.global_pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_model(model_name: str = "resnet18", pretrained: bool = True,
                num_classes: int = 7, dropout: float = 0.3,
                fer_stem: bool = True):
    """
    Create a ResNet+CBAM model.

    Newly-initialised parameters (the adapted stem conv, the four CBAM
    modules, and the classifier head) are tagged with ``p.is_new = True``.
    train.py reads that flag to assign them a higher learning rate; the
    pretrained backbone params use the lower backbone LR.

    Returns (model, feat_dim).
    """
    import timm

    try:
        bb = timm.create_model(model_name, pretrained=pretrained,
                               in_chans=3, num_classes=0, drop_rate=0.0)
    except Exception as e:  # offline / firewalled machine -> random init
        if pretrained:
            print(f"[model] pretrained download failed ({type(e).__name__}: "
                  f"{str(e)[:140]}). Falling back to random init.")
            bb = timm.create_model(model_name, pretrained=False,
                                   in_chans=3, num_classes=0, drop_rate=0.0)
        else:
            raise

    channels = _stage_channels(bb)
    feat_dim = channels[-1]

    # ---- FER-tuned stem: 3x3 stride-1 conv, no maxpool ----
    # CRITICAL FIX: instead of randomly re-initialising the stem (which threw
    # away the pretrained low-level features and, combined with the freeze
    # warm-up, fed garbage to frozen BatchNorms), we INITIALISE the new 3x3
    # stem from the PRETRAINED 7x7 conv by taking its central 3x3 window. This
    # preserves the transferred edge/texture filters while giving a stride-1
    # stem suited to 48x48. Falls back to Kaiming if the source isn't 7x7
    # (e.g. random-init / non-standard backbone).
    if fer_stem:
        old_conv = bb.conv1
        new_conv = nn.Conv2d(3, old_conv.out_channels, kernel_size=3,
                             stride=1, padding=1, bias=False)
        with torch.no_grad():
            w = old_conv.weight
            if w.shape[-1] == 7 and w.shape[-2] == 7:
                new_conv.weight.copy_(w[:, :, 2:5, 2:5].contiguous())
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out",
                                        nonlinearity="relu")
        bb.conv1 = new_conv
        bb.maxpool = nn.Identity()
        _mark_new(bb.conv1)

    model = ResNetCBAM(bb, channels, num_classes=num_classes,
                       dropout=dropout, fer_stem=fer_stem)
    return model, feat_dim


if __name__ == "__main__":
    m, fd = build_model(pretrained=False)  # works offline
    n = sum(p.numel() for p in m.parameters())
    n_new = sum(p.numel() for p in m.parameters() if getattr(p, "is_new", False))
    print(f"resnet18 + CBAM parameters: {n/1e6:.2f}M "
          f"(new/scratch {n_new/1e6:.2f}M, pretrained {(n-n_new)/1e6:.2f}M; "
          f"feat dim {fd})")
    y = m(torch.randn(2, 3, 48, 48))
    print("output shape:", tuple(y.shape))
