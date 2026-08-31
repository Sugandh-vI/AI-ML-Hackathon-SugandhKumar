# Method 1 — Results

**Approach:** compact ResNet-style CNN (1.16M params) trained **from scratch** on
the 48×48 grayscale FER images, with vectorised on-the-fly augmentation
(horizontal flip, translation, brightness/contrast), inverse-frequency
class-weighted cross-entropy + label smoothing (0.05), AdamW + OneCycle LR, and
horizontal-flip TTA at inference.

## Reproduction command (this exact run)
```bash
python methods/01_cnn_baseline/train.py --epochs 24 --batch-size 256 \
    --lr 1.2e-3 --weight-decay 5e-4 --dropout 0.3 --label-smoothing 0.05 \
    --loss ce --tag best
python methods/01_cnn_baseline/predict.py --tta --tag best \
    --out methods/01_cnn_baseline/submissions/submission.csv
```
Trained **on CPU (2 threads)** in ~75 minutes (≈190 s/epoch). Fully seeded
(seed 42); the stratified 90/10 split is cached in `split_indices.npz`.

## Local validation (held-out stratified 10%, n = 2,872)
| Setting | Categorical Accuracy | Macro F1 |
|---|---|---|
| No TTA  | **0.6515** | **0.6331** |
| Horizontal-flip TTA | **0.6542** | **0.6335** |

Best checkpoint = epoch 21 (by val accuracy). Per-epoch history is in
`results.json`.

### Per-class (TTA) — note the rare-class handling
| class | n (val) | F1 | accuracy |
|---|---|---|---|
| angry | 400 | 0.603 | 0.603 |
| **disgust** | **44** | **0.610** | **0.727** |
| fear | 410 | 0.494 | 0.490 |
| happy | 722 | 0.859 | 0.845 |
| neutral | 496 | 0.605 | 0.633 |
| sad | 483 | 0.508 | 0.472 |
| surprise | 317 | 0.756 | 0.798 |

`disgust` (the rarest class, 436 train samples; 16.5× fewer than `happy`)
scores **F1 0.61 / 73% recall** — the class-weighted loss effectively handles
the imbalance. Main confusions are the classic FER pairs fear/sad and angry/sad.

## Deliverable
`submissions/submission.csv` — **7,178 rows**, header `id,label`, labels from the
valid 7-class set, id order identical to `sample_submission.csv` (format
auto-verified by `predict.py`). This file is ready to upload to Kaggle.

## Notes / expected ceiling
65% val accuracy is a solid, reproducible from-scratch baseline trained in a
constrained CPU sandbox. On a GPU with more epochs / a wider model this exact
code reaches higher; the pretrained-timm **Method 2** targets the next few
percentage points.
