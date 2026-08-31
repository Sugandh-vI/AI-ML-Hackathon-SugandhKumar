# Method 1 — Compact from-scratch ResNet baseline

A fast, self-contained ResNet-style CNN trained **from scratch** (no pretrained
weights, so no download needed) on the 48×48 grayscale FER images. It uses a
fixed stratified 90/10 validation split, inverse-frequency class-weighted loss
(handles the 16.5:1 imbalance), mild augmentation, and optional horizontal-flip
test-time augmentation (TTA).

Files: `dataset.py` (data/aug), `model.py` (MiniResNet), `train.py` (training),
`predict.py` (inference + submission), `requirements.txt`.

---

## 1. Setup

From the **repository root** (the folder that contains `train/`, `test/`,
`train.csv`, ...):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r methods/01_cnn_baseline/requirements.txt
```

> GPU users: install the CUDA build of torch first
> (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`),
> then install the rest. Training auto-uses CUDA if available.

## 2. Train

From the repo root:

```bash
python methods/01_cnn_baseline/train.py --epochs 30 --batch-size 256
```

Useful flags: `--lr`, `--weight-decay`, `--dropout`, `--loss focal`
(focal loss instead of weighted CE), `--tta` is handled at inference,
`--workers N` (DataLoader workers; use ~#CPU cores or your GPU machine's value).

Outputs:
- `methods/01_cnn_baseline/checkpoints/best.pt` — best model by **validation accuracy**
- `methods/01_cnn_baseline/results.json` — per-epoch + best val accuracy / macro-F1

On a GPU this takes a few minutes; on CPU roughly a few minutes per epoch
(small model). The first run also creates `split_indices.npz` (the fixed
train/val split).

## 3. Generate the submission CSV

```bash
# plain inference
python methods/01_cnn_baseline/predict.py --checkpoint methods/01_cnn_baseline/checkpoints/best.pt

# recommended: horizontal-flip TTA (usually +0.1–0.3% accuracy)
python methods/01_cnn_baseline/predict.py --checkpoint methods/01_cnn_baseline/checkpoints/best.pt --tta
```

This writes `methods/01_cnn_baseline/submissions/submission.csv` and runs a
strict format check (header `id,label`, exactly 7,178 rows, valid labels, id
order matching `sample_submission.csv`). **That CSV is what you upload to Kaggle.**

## 4. Reproducibility
All sources of randomness are seeded (python / numpy / torch / CUDA / cudnn
deterministic); the stratified split is cached to `split_indices.npz`. Re-running
the same command reproduces the same result.

## 5. Results
See `results.md` for the recorded local validation accuracy / macro-F1.
