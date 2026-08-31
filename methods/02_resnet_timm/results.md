# Method 2 — Results (pretrained timm ResNet fine-tune)

**Approach:** fine-tune a pretrained ImageNet backbone (default **ResNet18**,
11.18M params). Grayscale 48×48 images are replicated to 3 channels and
normalised with ImageNet statistics; the new classifier head is warmed up for
one epoch, then the whole network is fine-tuned with a lower backbone LR
(`AdamW`, OneCycle, differential LR). Same stratified 90/10 split,
class-weighted CE + label smoothing, batch augmentation and flip-TTA as Method 1,
so validation numbers are directly comparable.

## Code status
- ✅ **Full pipeline tested end-to-end in the sandbox** in offline mode
  (`--no-pretrained`, random init): `train.py` trains and saves the best
  checkpoint; `predict.py` writes a format-valid 7,178-row submission.
  ~133 s/epoch on CPU for resnet18 (a GPU is strongly recommended).
- ⚠️ **Pretrained weights could not be downloaded in the sandbox** because its
  network is a PyPI-only whitelist (HuggingFace / download.pytorch.org are
  blocked). On a normal internet-connected machine, `timm` downloads the
  ImageNet weights automatically on first run.

## How to get the real (pretrained) result locally
```bash
# GPU recommended; first run downloads resnet18 ImageNet weights
python methods/02_resnet_timm/train.py --model resnet18 --epochs 25 --pretrained
python methods/02_resnet_timm/predict.py --tta        # -> submissions/submission.csv
```
Then record the printed best val acc / macro-F1 here.

## Recorded local validation
| Variant | Val Accuracy | Macro F1 | Notes |
|---|---|---|---|
| resnet18, **random init**, 1 epoch (sandbox smoke test) | 0.221 | 0.204 | pipeline validation only — not a real result |
| resnet18, **pretrained**, 25 epochs | _run locally_ | _run locally_ | expected ≈ 0.70–0.73 |

> Expected ceiling: fine-tuned ResNet18/50 on FER2013 typically reaches
> **~70–73%** test accuracy — a few points above the from-scratch Method 1
> (~65%). Run it locally and paste the actual val numbers above; if it beats
> Method 1, submit `methods/02_resnet_timm/submissions/submission.csv`.

## Offline fallback
On any machine without internet, `--no-pretrained` still runs the entire
pipeline (random init); that is strictly worse and is only meant for smoke
testing — use Method 1 for the self-contained no-download baseline.
