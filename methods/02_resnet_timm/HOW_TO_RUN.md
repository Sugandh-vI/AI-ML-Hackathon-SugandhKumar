# Method 2 — Pretrained timm backbone fine-tuned for FER

Fine-tune a pretrained ImageNet backbone (default **ResNet18**) for the 7-way
FER task. Grayscale 48×48 images are replicated to 3 channels and normalised
with ImageNet statistics. The new classifier head is trained for a short warm-up,
then the whole network is fine-tuned with a lower backbone LR. Uses the same
stratified 90/10 split, class-weighted loss, batch augmentation and flip-TTA as
Method 1, so local-validation numbers are directly comparable.

> **Why pretrained helps:** ImageNet features transfer well to faces even at
> low resolution; a fine-tuned ResNet typically beats the from-scratch CNN by
> a few percentage points on FER2013. A GPU is strongly recommended.

Files: `dataset.py`, `model.py`, `train.py`, `predict.py`, `requirements.txt`.

---

## 1. Setup

From the **repository root**:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate

# Recommended: install a CUDA build of torch first (GPU), e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r methods/02_resnet_timm/requirements.txt
```

> The first training run downloads ImageNet weights from HuggingFace via timm
> (~45 MB for resnet18). This needs internet on first run; weights are cached
> afterwards. On a firewalled/offline machine use `--no-pretrained` (random
> init) — the pipeline still runs but accuracy will be lower (that's Method 1's
> territory, which is fully self-contained).

## 2. Train

```bash
# ResNet18, pretrained, full fine-tune (recommended, GPU)
python methods/02_resnet_timm/train.py --epochs 25 --pretrained

# Larger / different backbone (downloads that model's weights)
python methods/02_resnet_timm/train.py --model resnet50 --epochs 25 --pretrained
python methods/02_resnet_timm/train.py --model efficientnet_b0 --epochs 25 --pretrained

# Offline smoke test (no weight download)
python methods/02_resnet_timm/train.py --epochs 3 --no-pretrained --tag smoke
```

Outputs: `checkpoints/best.pt` (best val accuracy) and `results.json`.

Key flags: `--model`, `--epochs`, `--batch-size`, `--lr` (backbone LR),
`--head-lr` (classifier LR), `--dropout`, `--loss focal`,
`--warmup-epochs N` (head-only epochs before unfreezing), `--no-pretrained`.

## 3. Generate the submission CSV

```bash
python methods/02_resnet_timm/predict.py --tta
```

Writes `methods/02_resnet_timm/submissions/submission.csv` and runs the strict
format check (header `id,label`, 7,178 rows, valid labels, id order matching
`sample_submission.csv`). Upload that file to Kaggle.

## 4. Reproducibility
Seeded (python/numpy/torch/CUDA/cudnn deterministic); stratified split cached in
`split_indices.npz`; ImageNet normalisation constants fixed in `dataset.py`.

## 5. Results
See `results.md` for recorded local validation accuracy / macro-F1.
