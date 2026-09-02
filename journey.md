# FER Hackathon — Working Journey Log

> Hand this file to a fresh session to get up to speed immediately. Newest entries at the bottom of each section.

## 1. The task
- **Facial Expression Recognition (FER):** classify **48×48 grayscale** face crops into **7** emotion classes:
  `angry, disgust, fear, happy, neutral, sad, surprise`.
- **Data (repo root):** `train/` (28,709 imgs), `test/` (7,178 imgs), `train.csv` (id→label),
  `test.csv` (ids), `sample_submission.csv` (`id,label`, 7,178 rows).
- **Metric:** Categorical Accuracy (primary), tie-break Macro-F1. Leaderboard 50/50 public/private.
- **Imbalance:** `disgust` **436** vs `happy` **7,215** (**16.5:1**) — handled with class-weighted CE.
- This is **FER2013 repackaged** (train = FER2013 train; test = FER2013 test, split 50/50 public/private).
  FER2013 references: from-scratch tuned CNN ≈ 68–73%; fine-tuned pretrained ResNet ≈ 72–75%; SOTA ≈ 75–76%.

## 2. Environment notes (this sandbox)
- Linux, **CPU-only (2 cores), ~3.8 GB RAM, ~20 GB free disk**. No GPU.
- Python 3.11 venv at repo root `.venv/` (gitignored): torch 2.13 (CPU), torchvision 0.28,
  timm 1.0.29, scikit-learn 1.9, pandas, numpy, pillow, tqdm.
- **Network is a PyPI-only whitelist.** `files.pythonhosted.org` works (so `pip install` works), but
  `huggingface.co`, `hf-mirror.com`, and `download.pytorch.org` are blocked (SSL EOF / curl 000).
  ⇒ **pretrained ImageNet weights CANNOT be downloaded in the sandbox**; they will download fine on a
  normal machine. torch CPU wheel installed from PyPI (bundles CUDA libs but runs on CPU).
- CPU throughput: loading all 28,709 imgs into RAM ≈ 3–8 s (66 MB uint8). Method-1 CNN (1.16M) ≈
  **190 s/epoch**; Method-2 resnet18 (11M) ≈ **133 s/epoch** (2 threads).

## 3. Data verification (DONE — images are real)
- `train/` = **28,709** files, `test/` = **7,178** files; match CSVs exactly (0 missing/extra).
- All sampled images (3,000/folder): **valid JPEG, mode `L`, exactly 48×48, zero corrupt**; JPEG magic
  bytes `ff d8 ff`; visually inspected one smiling train face (label=happy ✓) and one test face.
- Class counts: angry 3,995 | disgust **436** | fear 4,097 | happy 7,215 | neutral 4,965 | sad 4,830 | surprise 3,171.
- `sample_submission.csv`: 7,178 rows, cols `[id,label]`, id order == `test.csv`.

## 4. Key decisions and why
- **Method 1 = compact ResNet trained from scratch** (no downloads → fully trainable & validated even in
  the firewalled sandbox). Establishes the whole reproducible pipeline and gives a guaranteed submission.
- **Method 2 = fine-tuned pretrained timm ResNet** (higher ceiling). Code written + smoke-tested here;
  pretrained run must be executed on the user's internet-connected (ideally GPU) machine.
- **Fast in-RAM tensor pipeline:** all images in a tensor; augmentation vectorised over whole batches
  (horizontal flip, affine translation via grid_sample, brightness/contrast) — much faster than per-image
  PIL transforms on CPU.
- **Fixed stratified 90/10 split, seed 42, cached `split_indices.npz`** (identical across methods). Local
  val drives iteration (only 5 Kaggle submissions/day).
- **Inverse-frequency class-weighted CE + label smoothing 0.05** (focal loss available via `--loss focal`).
- **AdamW + OneCycleLR**, cosine anneal (24 epochs Method 1), head warm-up + differential LR (Method 2).
- **Horizontal-flip TTA** validated on val: +0.27% acc (Method 1). Submission CSV format is auto-verified.
- Everything seeded (python/numpy/torch/CUDA/cudnn deterministic).

## 5. Method status board
| Folder | Approach | Local Val Acc | Local Val Macro-F1 | Status |
|---|---|---|---|---|
| `methods/01_cnn_baseline/` | From-scratch MiniResNet (1.16M), weighted CE + flip-TTA | **0.6542** (TTA) / 0.6515 | **0.6335** / 0.6331 | ✅ working, submission ready |
| `methods/02_resnet_timm/` | Pretrained timm resnet18 fine-tune (naive) | user reported < Method 1 | — | ⚪ superseded by Method 3 (was a generic fine-tune, no FER attention) |
| `methods/03_resnet_cbam/` | **ResNet18/34 + CBAM attention, FER-tuned (3×3 stem)**; pretrained, cuda>mps>cpu | first run 0.0153 (broken recipe) → **FIXED** (no broken freeze; retrain on M4) | — | 🔧 training bug fixed on `fix/method3-resnet-cbam-training-collapse`; architecture never the problem, awaiting a clean run |
| `methods/04_efficientface_ldl/` | EfficientFace-style lightweight student (0.38M) + LDG teacher, **Label Distribution Learning**, from-scratch, cuda>mps>cpu | _run on M4_ | _run locally_ | 🟡 code + smoke-tested (stable); awaiting user training |

**Current best measured local score: Method 1 — 65.42% val accuracy / 63.35% macro-F1 (with TTA).**

> ⚠️ **Method 3's FIRST run was invalid (training blow-up) — the architecture (ResNet+CBAM) was never
> the problem and should NOT be ruled out.** User ran ResNet34+CBAM pretrained on M4: collapsed to 1.5%
> val / flat-line for 28 epochs right after the backbone unfroze.
> **Root cause (diagnosed + fixed):** the old freeze-warm-up set `requires_grad=False` on the pretrained
> backbone but kept `model.train()`, so **BatchNorm layers kept updating their running stats while frozen**
> — and because the FER stem conv was randomly re-initialised, garbage activations flowed into the
> pretrained BNs and overwrote their running stats. At unfreeze the backbone sat on corrupted BNs and
> collapsed (predicts one class, saturated → zero learning). Compounded by: `OneCycleLR` was already
> ramping the frozen backbone's LR (abrupt high LR at unfreeze) and there was no grad clipping/NaN guard.
> **Fix (branch `fix/method3-resnet-cbam-training-collapse`):** (1) removed the freeze/unfreeze entirely —
> all weights fine-tune together from epoch 1 with differential LR (backbone 1e-4, new stem/CBAM/head 1e-3);
> (2) warmup→cosine LR, smooth, for both groups; (3) grad clipping 1.0; (4) NaN/inf + loss-ceiling + epoch-
> spike guards that abort with `TrainingInstabilityError`; (5) per-batch loss logging; (6) the 3×3 FER stem
> is now initialised from the pretrained 7×7 conv (centre crop) instead of random init. Smoke-tested on CPU:
> loss finite/stable, LR ramps smoothly across the epoch boundary (no jump), guard provokes on an absurd LR.
> **Action:** re-run `train.py --model resnet34 --epochs 30 --pretrained` on the M4 and discard the old CSV.

Notable: rare class **disgust** (44 val samples) reaches **F1 0.61 / 73% recall** — imbalance handling works.
Hardest classes: fear (0.49) and sad (0.51) — classic fear/sad + angry/sad confusions.

## 6. Running log (chronological)
1. Verified repo access: both image folders fully synced (28,709 / 7,178); images decode as real 48×48 gray JPEGs.
2. Created `.venv`, installed torch/torchvision/timm/sklearn. Discovered network = PyPI-only whitelist (HF/pytorch blocked).
3. Benchmarked CPU throughput; built fast in-RAM tensor + vectorised-augmentation pipeline.
4. Method 1: wrote dataset/model/train/predict, requirements + HOW_TO_RUN. Smoke-tested, then fixed slow
   PIL-loader by switching to vectorised batch augmentation.
5. Method 1 full training: **24 epochs, ~75 min on CPU → best val 65.15% acc / 63.31% F1 (epoch 21)**;
   flip-TTA → **65.42% / 63.35%**. Generated + format-verified `submission.csv`. Per-class analysis done.
6. Method 2: wrote self-contained dataset/model/train/predict + docs; smoke-tested end-to-end offline
   (`--no-pretrained`, 1 epoch) — train + predict + format check all pass. Pretrained run pending on user machine.
7. Committed code on branch `feat/method1-cnn-baseline-and-method2-timm` (pushed; remote `44fde167`).
8. **Research session (no code):** confirmed data is *exactly* FER2013 (28,709 train = canonical Training
   split; 7,178 test = PublicTest 3,589 + PrivateTest 3,589 = the 50/50 leaderboard). Human acc ~65.5%;
   honest single-net SOTA ~72–74%; ensembles ~75%. Key finding: generic ImageNet depth/pretraining does NOT
   win on 48×48 — FER-specific attention, augmentation, noise-robust losses, and ensembling do. Plain
   ResNet18 ≈68% → **ResNet18+CBAM ≈72.7–73.7%**; pure ViTs underperform here (~71.5%); POSTER/DAN-style
   landmark two-stream transformers are heavy and need landmark detectors (skip on MacBook). FER2013 is
   label-noisy but the hidden test uses original labels, so we keep the original 7-class target.
   Ranked shortlist: (1) ResNet+CBAM, (2) EfficientFace+LDL, (3) EmoNeXt-Tiny/ConvNeXt+STN, (4) ensemble.
9. **Method 3 (`03_resnet_cbam`) implemented** per pick #1 and pushed on `feat/method3-resnet-cbam`.
   ResNet18/34 + CBAM after every residual stage, FER 3×3 stem, pretrained, differential LR + 1-epoch
   backbone warm-up, device cuda>mps>cpu, single flip-TTA submission. Smoke-tested OK in sandbox.
10. **Method 3 user run FAILED via training instability (NOT an architecture verdict)** — see warning block
    in §5: collapsed to 1.5% val / flatline right after unfreeze on M4. Logged; CBAM not re-attempted yet.
11. **Method 4 (`04_efficientface_ldl`) implemented** per research pick #2, pushed on
    `feat/method4-efficientface-ldl`. EfficientFace-style lightweight student (depthwise-separable +
    channel-spatial modulator, 0.38M) + from-scratch LDG teacher (11.2M); student trained with LDL against
    teacher soft distributions blended (0.6) with class-weighted hard CE (0.4) — the AAAI'21 EfficientFace
    label-enhancement mechanism. 1-channel grayscale, dataset-computed normalisation (mean 0.508/std 0.255),
    no pretrained weights → **no freeze/unfreeze transition**. Mild 16× downsample (pre-GAP 6×6 at 48px);
    gentle aug (flip, ±10° rot, ±3px shift, mild brightness/contrast; no crops/erasing). Stability:
    gradient-clip, NaN/inf + epoch-loss-spike abort, warmup+cosine LR, per-batch loss logging. Smoke test
    (5 batches/stage, CPU): teacher & student losses finite & ~2.0, smooth warmup LR, no spikes; predict
    format check passes. **Awaiting real training on the M4; expect student val ~0.66–0.71.**
12. **Method 4 teacher/student smoke logs from user's M4 look healthy** (teacher val 26.7% → 45.1% in 2
    epochs, loss ~2.04 → 1.72, no spikes) — no action, full run continues.
13. **Strategy note:** judge methods purely on leaderboard/val accuracy now (model size/efficiency is not a
    goal). **Method 3 ResNet+CBAM fixed** (strongest literature backing: 68% plain → ~72.7–73.7% with CBAM):
    diagnosed the BN-running-stats-freeze bug + OneCycleLR-at-unfreeze + missing guards; rewrote recipe (no
    freeze, warmup→cosine differential LR, grad clip, fail-fast instability guards, pretrained-stem centre
    crop init). Smoke-verified stable; pushed on `fix/method3-resnet-cbam-training-collapse` for the user's
    full retrain. predict.py inference batch lowered 512→128 (light on any device).

## 7. Next steps (priority order)
1. **[user] Train Method 3 on the M4 MacBook (uses MPS automatically):**
   `python methods/03_resnet_cbam/train.py --model resnet18 --epochs 30 --pretrained` then
   `python methods/03_resnet_cbam/predict.py` → `submissions/submission_resnet_cbam.csv` (flip-TTA default).
   Expect val acc **~0.70–0.73** / macro-F1 ~0.68–0.71. Report the printed best val acc/F1 back; if it beats
   Method 1 (0.654), submit this CSV. Optionally also try `--model resnet34`.
2. If Method 3 lands as expected, build research pick #2 **`04_efficientface_ldl`** (lightweight ~1.3M net +
   label-distribution learning for noise/imbalance) as a diverse family, then a small ensemble + flip-TTA.
3. If Method 3 disappoints (< ~0.68), debug before adding methods (check MPS actually used, aug not too
   aggressive, LR/weight-decay, try 40 epochs / focal loss).
4. Keep `journey.md` + each folder's `results.md` updated; commit per-method branches; never merge to `main`.

## 8. Git
- Working/branch rule: never push to `main`. Method work lives on `feat/method1-cnn-baseline-and-method2-timm`.
- Checkpoints (`.pt`), `.venv/`, logs, `__pycache__` are gitignored; submission CSVs, split `.npz`, and
  `results.md`/`results.json` are committed for review/verification.
