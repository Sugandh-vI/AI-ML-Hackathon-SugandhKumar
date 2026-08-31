"""
Model for Method 2 — a pretrained ImageNet backbone from ``timm`` fine-tuned
for the 7-way FER task.

The FER images are 48x48 grayscale replicated to 3 channels. We take a timm
ResNet (default ``resnet18`` — a good speed/accuracy tradeoff; larger variants
like ``resnet50`` / ``efficientnet_b0`` are a flag away) and replace its
classifier head with a fresh dropout + 7-way linear layer.

Pretrained weights are downloaded from HuggingFace by timm on first use. If
that download fails (e.g. an offline / firewalled machine), passing
``pretrained=False`` falls back to random init so the whole pipeline still runs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def build_model(model_name: str = "resnet18", pretrained: bool = True,
                num_classes: int = 7, dropout: float = 0.25) -> nn.Module:
    """
    Create a timm backbone with a new classification head.

    Parameters
    ----------
    model_name : any timm model (e.g. resnet18, resnet50, efficientnet_b0).
    pretrained : load ImageNet weights (requires HF access on first run).
    """
    import timm

    try:
        net = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,          # drop the ImageNet head -> returns features
            drop_rate=0.0,
        )
    except Exception as e:  # noqa: BLE001 - fall back gracefully when offline
        if pretrained:
            print(f"[model] pretrained download failed ({type(e).__name__}: "
                  f"{str(e)[:160]}). Falling back to random init.")
            net = timm.create_model(model_name, pretrained=False,
                                    in_chans=3, num_classes=0)
        else:
            raise

    feat_dim = net.num_features
    head = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(feat_dim, num_classes),
    )

    class FERModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head

        def forward(self, x):
            return self.head(self.backbone(x))

    return FERModel(net, head)


if __name__ == "__main__":
    m = build_model(pretrained=False)  # works offline
    n = sum(p.numel() for p in m.parameters())
    print(f"resnet18 (random init) parameters: {n/1e6:.2f}M")
    y = m(torch.randn(2, 3, 48, 48))
    print("output shape:", tuple(y.shape))
