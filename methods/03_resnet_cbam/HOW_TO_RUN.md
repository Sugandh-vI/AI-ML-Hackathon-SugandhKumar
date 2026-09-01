# Method 3 — ResNet + CBAM attention (FER-tuned)

A ResNet18/34 backbone with **CBAM** (channel + spatial attention) inserted
after every residual stage, plus a FER-specific 3×3 stem (no aggressive early
pooling). Grayscale 48×48 images are replicated to 3 channels and normalised
with ImageNet stats. It uses the same stratified 90/10 split, class-weighted CE
+ label smoothing, vectorised batch augmentation and flip-TTA as Methods 1/2,
so validation numbers are directly comparable.

**Why CBAM:** plain ResNet18 is ~68% on FER2013; adding CBAM attention lifts it
to **~72.7–73.7%** in the literature — attention focusing on the small local
facial regions that separate the hard classes (fear/sad, angry/sad), not model
depth, is what helps at this resolution.

Files: `dataset.py`, `model.py`, `train.py`, `predict.py`, `requirements.txt`.

---

## 1. Setup (run from the repo root)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r methods/03_resnet_cbam/requirements.txt
```

> **Apple Silicon (your M4 MacBook Air):** `pip install torch torchvision`
> gives you the build with **MPS** support. Training auto-detects and uses
> `cuda > mps > cpu`, so on your Mac it will print `Device: mps`.
> The first `--pretrained` run downloads ImageNet weights from HuggingFace
> (~45 MB for resnet18) and caches them; after that it works offline.

## 2. Train (recommended commands)

```bash
# ResNet18 + CBAM, pretrained, 30 epochs (good default; MPS)
python methods/03_resnet_cbam/train.py --model resnet18 --epochs 30 --pretrained

# Slightly bigger backbone (a bit slower, often +0.2-0.5%)
python methods/03_resnet_cbam/train.py --model resnet34 --epochs 30 --pretrained
```

Useful flags: `--batch-size` (try 256; lower to 128 if memory is tight),
`--lr` (backbone LR, default 3e-4), `--head-lr` (new CBAM/stem/head LR,
default 3e-3), `--dropout`, `--loss focal`, `--warmup-epochs` (default 1),
`--no-pretrained` (random init), `--tag NAME`.

Outputs: `checkpoints/best.pt` (best by **validation accuracy**) and
`results.json` (per-epoch history + best val acc / macro-F1).

### Fast smoke test (optional, ~1 minute)
```bash
python methods/03_resnet_cbam/train.py --no-pretrained --warmup-epochs 0 \
    --epochs 1 --max-batches 3
```
This runs a few batches only to confirm the pipeline works; it writes no
checkpoint.

## 3. Generate the submission CSV (single file)

```bash
python methods/03_resnet_cbam/predict.py
```

This writes exactly one file:
`methods/03_resnet_cbam/submissions/submission_resnet_cbam.csv`, with
**horizontal-flip TTA on by default** (the small validated boost; use
`--no-tta` only to ablate). It runs the strict format check (header `id,label`,
exactly 7,178 rows, valid labels, id order matching `sample_submission.csv`).
**Upload that CSV to Kaggle.**

## 4. What accuracy to expect (so you can tell if the run is on track)
Based on FER2013 literature for this exact family:
- Plain ResNet18 ≈ 68%; **ResNet18 + CBAM ≈ 72.7–73.7%** test; ResNet34+CBAM
  similar/marginally higher.
- Our **local stratified 10% validation** tends to track the public test within
  ~1 point. So a healthy run should show **val accuracy climbing into the
  ~0.70–0.73** range by the final epochs (macro-F1 ~0.68–0.71). If it stalls
  below ~0.66, something is off (augmentation/LR/device) — check `results.json`.
- Comparison point: Method 1 (from-scratch CNN) = 0.654 val. This method should
  clearly beat it; if it doesn't after a full pretrained run, that's a signal to
  debug rather than to accept it.

## 5. Reproducibility
Seeded (python/numpy/torch/CUDA/MPS/cudnn deterministic); the stratified split
is cached in `split_indices.npz` (identical seed/algo as Methods 1 & 2);
ImageNet normalisation constants are fixed in `dataset.py`.
