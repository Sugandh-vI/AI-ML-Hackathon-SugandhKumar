# Method 4 — EfficientFace-style lightweight net + Label Distribution Learning (LDL)

A lightweight, depthwise-separable CNN (an **EfficientFace**-style student,
~0.38M params) with a channel-spatial modulator, trained with **Label
Distribution Learning (LDL)**. A separate, stronger from-scratch CNN (the
**Label Distribution Generator / LDG teacher**, ~11M) is trained first on the
hard labels; its softmax is used as a *soft target distribution* for the
student. This is the training strategy from *"Robust Lightweight Facial
Expression Recognition Network with Label Distribution Training"* (Zhao, Liu &
Zhou, **AAAI'21**), implemented with a small from-scratch teacher instead of the
paper's MS-Celeb-1M-pretrained ResNet-50, so the whole method **needs no
downloads and trains entirely from scratch**. Only the student is used for
inference.

**Why LDL here:** emotions are compounds/mixtures and FER2013 has label noise
and imbalance. Training on a soft distribution (instead of a hard one-hot)
smooths ambiguous labels, down-weights the pressure to memorize mislabels, and
gives the rare classes a denser signal — the student is distilled to the
teacher's distribution while still anchored by a class-weighted hard-label
term.

Files: `dataset.py`, `model.py`, `train.py`, `predict.py`, `requirements.txt`.

---

## 1. Setup (from the repo root)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r methods/04_efficientface_ldl/requirements.txt
```

> **Apple Silicon (your M4):** plain `pip install torch torchvision` gives MPS
> support; training auto-selects **`cuda > mps > cpu`** and prints `Device: mps`.
> No pretrained weights are downloaded by this method.

## 2. Train (single command runs both stages)

```bash
python methods/04_efficientface_ldl/train.py
```

This runs Stage 1 (teacher on hard labels) then Stage 2 (student with LDL),
saving `checkpoints/teacher.pt` and `checkpoints/best.pt` (the student) plus
`results.json`.

Common flags (defaults are already tuned):
```bash
python methods/04_efficientface_ldl/train.py \
    --teacher-epochs 25 --student-epochs 30 \
    --batch-size 256 --teacher-lr 1e-3 --student-lr 1e-3 \
    --ldl-weight 0.6            # 0.6 soft-distribution + 0.4 weighted hard CE
```

**Stability (built in, after Method 3's blow-up):**
- Trained **from scratch — there is NO pretrained freeze→unfreeze transition**
  (the step that collapsed Method 3). All weights are optimized together from
  epoch 1 with one smooth schedule.
- **Warmup + cosine LR** (linear warmup over the first epoch, then cosine
  decay) — the LR never jumps abruptly; the first-batch LR is ~2.5e-6 and ramps
  up to 1e-3.
- **Gradient clipping (norm 1.0)** every step.
- **Raw loss logged every epoch AND for the first batches**; the run **aborts
  with a clear error** on any NaN/inf loss or an order-of-magnitude epoch-loss
  spike (`TrainingInstabilityError`), instead of silently flat-lining.

Quick smoke test (a few batches, no checkpoints written):
```bash
python methods/04_efficientface_ldl/train.py --max-batches 5 --batch-size 64
```

## 3. Generate the submission CSV (single file)

```bash
python methods/04_efficientface_ldl/predict.py
```

Writes exactly one file:
`methods/04_efficientface_ldl/submissions/submission_efficientface_ldl.csv`,
with **horizontal-flip TTA on by default** (`--no-tta` to ablate), and runs the
strict format check (header `id,label`, 7,178 rows, valid labels, id order
matching `sample_submission.csv`). Upload that CSV to Kaggle.

## 4. Design details you asked about

- **Resolution:** total downsample is mild (**16×**: stem stride-2, then two
  stride-2 stage transitions) → spatial map goes **48→24→12→6**, so the
  pre-GAP feature map is **6×6** (verified in `model.py`). No aggressive 32×
  ImageNet stem that would collapse 48px to ~1.5px.
- **Gentle augmentation only** (safe for 48px faces): horizontal flip, rotation
  **±10°**, translation **±3 px**, and mild brightness/contrast jitter. **No
  random crops, no cutout/erasing, no heavy warping.** Rotation+translation use
  `grid_sample` with `padding_mode="border"` (works on CPU/CUDA/MPS).
- **Normalization:** **dataset-computed grayscale mean/std** (~0.508 / 0.255),
  single channel — NOT ImageNet stats (nothing is ImageNet-pretrained here).
- **LDL target construction:** we only have hard labels. Following EfficientFace,
  the soft distribution is produced by the **LDG teacher** (a CNN trained on the
  hard labels): `target_dist = softmax(teacher(x))`. The student minimizes
  `(1-w)·CE_weighted(student, hard_label) + w·CE(student, teacher_distribution)`
  with `w=0.6`. The teacher/softmax supplies the per-image emotion distribution
  (and naturally expresses Plutchik-style inter-emotion similarity), which is
  the paper's label-enhancement mechanism — not a guessed smoothing.

## 5. What accuracy to expect
The EfficientFace recipe's headline numbers are on RAF-DB/AffectNet (larger,
higher-res in-the-wild data). On **FER2013 48×48 from-scratch**, a reasonable
target for the distilled lightweight student is roughly **~0.66–0.71 val
accuracy / macro-F1 ~0.63–0.68** — on par with or modestly above Method 1
(0.654), with the benefit of being lightweight and noise-robust, and a
**different model family** (useful for a later ensemble). The teacher should be
slightly stronger than the student. Treat anything in that band as a healthy
run; if the loss spikes or val stalls below ~0.60, the stability guards will
abort early rather than waste a run.
