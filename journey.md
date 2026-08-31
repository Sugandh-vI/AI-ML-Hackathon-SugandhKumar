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
| `methods/02_resnet_timm/` | Pretrained timm resnet18 fine-tune | code-verified (offline 1ep = 0.22, smoke only) | — | 🟡 code ready; run pretrained on GPU locally |

**Current best local score: Method 1 — 65.42% val accuracy / 63.35% macro-F1 (with TTA).**
Deliverable ready: `methods/01_cnn_baseline/submissions/submission.csv` (7,178 rows, format-verified).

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
7. Committed code on branch `feat/method1-cnn-baseline-and-method2-timm`.

## 7. Next steps (priority order)
1. **[user] Run Method 2 with pretrained weights on a GPU machine:**
   `python methods/02_resnet_timm/train.py --model resnet18 --epochs 25 --pretrained` then
   `python methods/02_resnet_timm/predict.py --tta`. Record val acc/F1 in
   `methods/02_resnet_timm/results.md`. If > Method 1 (~65%), submit that CSV; else submit Method 1's.
   Also try `--model resnet50` / `efficientnet_b0`.
2. **Improve Method 1 (CPU-friendly, no downloads) if time permits:** longer training (40–50 epochs),
   wider channels / one more stage, stronger augmentation (small rotation, cutout/erasing), try
   `--loss focal`, and/or 5-fold bagging with per-fold TTA (each fold ~25 min). Target ~68–70% val.
3. Consider an ensemble of Method 1 + Method 2 probabilities (cheap at inference) once Method 2 scores exist.
4. Keep `journey.md` + each folder's `results.md` updated; commit per-method branches; never merge to `main`.

## 8. Git
- Working/branch rule: never push to `main`. Method work lives on `feat/method1-cnn-baseline-and-method2-timm`.
- Checkpoints (`.pt`), `.venv/`, logs, `__pycache__` are gitignored; submission CSVs, split `.npz`, and
  `results.md`/`results.json` are committed for review/verification.
