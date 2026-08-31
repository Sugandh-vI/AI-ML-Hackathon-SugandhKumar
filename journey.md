# FER Hackathon — Working Journey Log

> Hand this file to a fresh session to get up to speed immediately. Newest entries at the bottom of each section.

## 1. The task
- **Facial Expression Recognition (FER):** classify **48×48 grayscale** face crops into **7** emotion classes:
  `angry, disgust, fear, happy, neutral, sad, surprise`.
- **Data (in repo root):** `train/` (28,709 imgs), `test/` (7,178 imgs), `train.csv` (id→label),
  `test.csv` (ids), `sample_submission.csv` (`id,label`, 7,178 rows).
- **Metric:** Categorical Accuracy (primary), tie-break Macro-F1. Leaderboard 50/50 public/private.
- **Imbalance:** `disgust` has only **436** samples vs `happy` **7,215** (**16.5:1**). Must handle explicitly.
- This is the **FER2013** dataset repackaged (train = FER2013 train; test = FER2013 test, split 50/50 public/private).
  SOTA on FER2013 test ≈ 75–76% accuracy; a solid tuned CNN ≈ 70–73%; pretrained-backbone fine-tunes ≈ 72–75%.

## 2. Environment notes (this sandbox)
- Linux, **CPU-only (2 cores), ~3.8 GB RAM, ~20 GB free disk**. No GPU.
- Python 3.11 in a venv at repo root: `.venv/` (gitignored). torch 2.13 (CPU), torchvision 0.28,
  timm 1.0.29, scikit-learn 1.9, pandas, numpy, pillow, tqdm installed.
- `download.pytorch.org` is firewalled here (SSL EOF); PyPI works fine. So we install torch from PyPI
  (the wheel bundles CUDA libs but runs on CPU). Pretrained timm weights come from HuggingFace — see Method 2 notes.
- **CPU training throughput measured:** a ~0.9M-param ResNet ≈ **237 img/s** (batch 256, 2 threads) ≈ **~2 min/epoch**.
  All 28,709 imgs load into a 66 MB uint8 array in ~6s. ⇒ Real (short) training is feasible here; the user
  should run the full-epoch config on their own GPU for the leaderboard.

## 3. Data verification (DONE — images are real)
- Counts: `train/` = **28,709** files, `test/` = **7,178** files. Match CSVs exactly.
- All sampled images (3,000 per folder): **JPEG, mode `L` (grayscale), size 48×48, zero corrupt**.
- Decoded pixels confirmed (min/max/mean look normal; visually inspected one happy train face + one test face).
- Integrity: every `train.csv`/`test.csv` id exists on disk and vice-versa (0 mismatches).
- `sample_submission.csv`: 7,178 rows, columns `[id, label]`, id order identical to `test.csv`.
- Class counts: angry 3,995 | disgust **436** | fear 4,097 | happy 7,215 | neutral 4,965 | sad 4,830 | surprise 3,171.

## 4. Key decisions and why
- **Start with a compact from-scratch ResNet (Method 1), not a big pretrained model first**, because:
  (a) it needs **no pretrained-weight download** (robust to network/firewall), (b) on 48×48 grayscale a well-tuned
  CNN is competitive and trains fast, (c) it gives a guaranteed clean end-to-end baseline + submission in hours,
  (d) it establishes the whole reproducible pipeline (split, aug, imbalance handling, TTA, submission) that later
  methods reuse. Then move to pretrained timm backbones (Method 2+) for higher ceiling.
- **Fixed stratified 90/10 train/val split** (seed 42, saved as `split_indices.npy`) so all methods/method-compare use
  the same held-out set; val acc & macro-F1 drive iteration (only 5 Kaggle submissions/day).
- **Class-weighted cross-entropy** (weights ∝ 1/freq) + mild label smoothing to address the 16.5:1 imbalance;
  focal loss available as a flag for comparison.
- **Augmentation:** horizontal flip, small rotation (±10°), mild random-resized-crop, mild brightness/contrast
  (grayscale-safe). All grayscale-safe.
- **TTA:** horizontal-flip averaging at inference.
- Everything is seeded (python, numpy, torch, CUDA, cudnn deterministic) for reproducibility.

## 5. Method status board
| Folder | Approach | Local Val Acc | Local Val Macro-F1 | Status |
|---|---|---|---|---|
| `methods/01_cnn_baseline/` | Compact ResNet (from scratch), weighted CE + TTA | — | — | in progress |
| `methods/02_resnet_timm/` | Pretrained timm ResNet fine-tune (3-ch, grayscale-repeat) | — | — | planned |

## 6. Running log (chronological)
1. Verified repo access: both image folders fully synced (28,709 / 7,178), images decode as real 48×48 grayscale JPEGs.
2. Set up `.venv`, installed torch/torchvision/timm/sklearn. Benchmarked CPU throughput (~2 min/epoch for small CNN).
3. Created repo scaffolding (`.gitignore`, `journey.md`) and Method 1 folder.

## 7. Next step
- Finish + run `methods/01_cnn_baseline/` training (real epochs on CPU), record val acc / macro-F1 in its
  `results.md`, generate + format-check a submission CSV. Then build Method 2 (pretrained timm ResNet) and compare.
- After both produce local scores, pick the best for the actual Kaggle submission; commit that CSV.
