# Method 3 — ResNet + CBAM attention (FER-tuned) — STABILITY-FIXED

A ResNet18/34 backbone with **CBAM** (channel + spatial attention) after every
residual stage, plus a FER-specific stem (3×3 stride-1 conv, no aggressive
early pooling). Grayscale 48×48 images are replicated to 3 channels and
normalised with ImageNet stats. Same stratified 90/10 split, class-weighted CE
+ label smoothing, batch augmentation and flip-TTA as the other methods.

**Why CBAM:** plain ResNet18 ≈ 68% on FER2013; ResNet18 + CBAM ≈ **72.7–73.7%**
in the literature — attention focusing on the small local regions (eyes/mouth/
brow) that separate the hard classes, not model depth, is what helps.

> ⚠️ **This is the fixed recipe.** The first version collapsed to ~1.5% val and
> flat-lined. Root cause and fix are documented in `../../journey.md` (search
> "Method 3"). In short: the old freeze→unfreeze warm-up kept BatchNorm layers
> *updating their running stats while frozen* with a randomly-initialised stem
> feeding them, corrupting the pretrained BNs at unfreeze; OneCycleLR was also
> already ramping the (frozen) backbone LR, and there was no grad clipping/NaN
> guard. The new recipe removes the freeze entirely and trains all weights
> together from epoch 1 with a smooth warmup→cosine schedule.

Files: `dataset.py`, `model.py`, `train.py`, `predict.py`, `requirements.txt`.

---

## 1. Setup (from the repo root)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r methods/03_resnet_cbam/requirements.txt
```

> **Apple Silicon (M-series):** plain `pip install torch torchvision` gives
> MPS; training auto-selects **`cuda > mps > cpu`** and prints `Device: mps`.
> The first `--pretrained` run downloads ImageNet weights (~45 MB) via timm
> and caches them.

## 2. Train (recommended)

```bash
# ResNet18 + CBAM, pretrained, 30 epochs (default LRs are tuned for MPS fine-tune)
python methods/03_resnet_cbam/train.py --model resnet18 --epochs 30 --pretrained

# Slightly larger backbone
python methods/03_resnet_cbam/train.py --model resnet34 --epochs 30 --pretrained
```

Key flags (defaults already set for the fixed recipe):
`--lr 1e-4` (**max LR for the pretrained backbone — kept low**),
`--head-lr 1e-3` (max LR for the new stem conv / CBAM / head),
`--warmup-frac 0.05` (~1 epoch linear LR warm-up, then cosine decay),
`--batch-size 256` (lower to 128 if memory is tight),
`--clip 1.0` (gradient-norm clipping), `--dropout 0.3`, `--loss focal` optional,
`--no-pretrained` (random init). **There is no freeze/unfreeze step.**

**Built-in stability:** smooth warmup→cosine LR for both param groups (no
abrupt LR jump); gradient clipping every step; per-epoch + per-batch raw-loss
logging; and a **hard abort** (`TrainingInstabilityError`, non-zero exit) on
NaN/inf loss, loss above a ceiling, or an order-of-magnitude epoch loss spike —
so a divergence fails within seconds instead of burning the whole run.

Quick smoke test (a few batches, writes nothing):
```bash
python methods/03_resnet_cbam/train.py --no-pretrained --epochs 2 \
    --max-batches 6 --batch-size 32
```

## 3. Generate the submission CSV (single file)

```bash
python methods/03_resnet_cbam/predict.py
```

Writes exactly one file:
`methods/03_resnet_cbam/submissions/submission_resnet_cbam.csv`, with
**horizontal-flip TTA on by default** (`--no-tta` to ablate), and runs the
strict format check (header `id,label`, 7,178 rows, valid labels, id order
matching `sample_submission.csv`). Upload that CSV to Kaggle.

## 4. What accuracy to expect
Healthy pretrained run: local val accuracy climbing into **~0.70–0.73** /
macro-F1 ~0.68–0.71 by the final epochs (literature: ResNet18+CBAM 72.7–73.7%
on FER2013 test). If the loss ever spikes the run aborts; if val stalls below
~0.66 on a full pretrained run, lower `--lr` / `--head-lr` rather than accept it.

## 5. Reproducibility
Seeded (python/numpy/torch/CUDA/MPS/cudnn deterministic); the stratified split
is cached in `split_indices.npz` (identical seed/algo across methods); ImageNet
normalisation constants fixed in `dataset.py`.
