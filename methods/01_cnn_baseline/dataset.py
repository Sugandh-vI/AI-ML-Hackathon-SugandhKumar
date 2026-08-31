"""
Data loading + fast tensor augmentation for Method 1 (compact ResNet baseline).

Design
------
* Images are tiny (48x48 grayscale). We load EVERY image into RAM once (~66 MB
  for train as uint8) so training never touches the disk after startup.
* Augmentation is done *vectorised on whole batches as tensors* (random
  horizontal flip, random translation/shift-crop, brightness/contrast jitter).
  This is far faster on both CPU and GPU than per-image PIL transforms, and all
  augmentations are grayscale-safe.
* A fixed STRATIFIED 90/10 train/val split (seed 42) is cached to
  ``split_indices.npz`` so every run / every method uses the same held-out set.
* Class imbalance is handled at the loss level (inverse-frequency weights).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Paths and label bookkeeping
# ---------------------------------------------------------------------------
# repo root is two levels up from this file: methods/01_cnn_baseline/dataset.py
REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "train"
TEST_DIR = REPO_ROOT / "test"
TRAIN_CSV = REPO_ROOT / "train.csv"
TEST_CSV = REPO_ROOT / "test.csv"
SAMPLE_SUBMISSION = REPO_ROOT / "sample_submission.csv"

# Canonical class order (alphabetical).
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLS = {i: c for i, c in enumerate(CLASSES)}

VAL_FRACTION = 0.10
SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    """Seed python, numpy and torch for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Loading raw images into RAM
# ---------------------------------------------------------------------------
def _load_images(folder: Path, ids: list[str]) -> np.ndarray:
    """Load the given image ids from ``folder`` into a uint8 array (N, 48, 48)."""
    n = len(ids)
    out = np.empty((n, 48, 48), dtype=np.uint8)
    for i, name in enumerate(ids):
        img = Image.open(folder / name)
        if img.mode != "L":
            img = img.convert("L")
        out[i] = np.asarray(img.resize((48, 48)), dtype=np.uint8)
    return out


def load_train() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (images_uint8[N,48,48], labels_int[N], ids[N]) for the train set."""
    df = pd.read_csv(TRAIN_CSV)
    ids = df["id"].tolist()
    labels = np.array([CLS_TO_IDX[c] for c in df["label"]], dtype=np.int64)
    imgs = _load_images(TRAIN_DIR, ids)
    return imgs, labels, ids


def load_test() -> tuple[np.ndarray, list[str]]:
    """Return (images_uint8[N,48,48], ids[N]) for test (ids in test.csv order)."""
    df = pd.read_csv(TEST_CSV)
    ids = df["id"].tolist()
    imgs = _load_images(TEST_DIR, ids)
    return imgs, ids


# ---------------------------------------------------------------------------
# Train / validation split (stratified, fixed)
# ---------------------------------------------------------------------------
def make_split(labels: np.ndarray, seed: int = SEED,
               val_frac: float = VAL_FRACTION,
               cache_path: Path | str | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx); stratified, cached to ``cache_path``."""
    cache_path = Path(cache_path) if cache_path else None
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        return d["train_idx"], d["val_idx"]

    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    val_idx = np.array(sorted(val_idx), dtype=np.int64)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, train_idx=train_idx, val_idx=val_idx)
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Class weights / normalisation stats
# ---------------------------------------------------------------------------
def class_weights(labels: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights normalised to mean 1 (rare class -> larger)."""
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    w = counts.sum() / (len(CLASSES) * counts)
    return w.astype(np.float32)


def compute_mean_std(images_uint8: np.ndarray) -> tuple[float, float]:
    """Per-channel mean/std on a 0..1 scale."""
    x = images_uint8.astype(np.float32) / 255.0
    return float(x.mean()), float(x.std())


# ---------------------------------------------------------------------------
# Tensor dataset (returns 0..1 float tensors; augmentation/normalisation
# happen on full batches in the training loop for speed)
# ---------------------------------------------------------------------------
class FERTensorDataset(Dataset):
    """
    Serves float tensors in [0,1] of shape [1,48,48] (and integer labels, or
    None for test). All images are held in a single tensor in RAM.
    """

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray | None,
                 indices: np.ndarray | None = None):
        x = images_uint8 if indices is None else images_uint8[indices]
        self.x = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)
        self.labels = None
        if labels is not None:
            y = labels if indices is None else labels[indices]
            self.labels = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        if self.labels is None:
            return self.x[i]
        return self.x[i], int(self.labels[i])


# ---------------------------------------------------------------------------
# Fast vectorised batch augmentation (all in [0,1], shape [B,1,H,W])
# ---------------------------------------------------------------------------
def augment_batch(x: torch.Tensor, max_shift_px: int = 4) -> torch.Tensor:
    """
    Grayscale-safe augmentation on a whole batch (fully vectorised):
      * random horizontal flip per sample
      * random translation (bilinear grid_sample with reflection padding)
      * random global brightness (additive) / contrast (multiplicative) jitter

    Input/output are float tensors in [0,1] with shape [B,1,H,W].
    """
    import torch.nn.functional as F

    b, _, h, w = x.shape

    # --- random horizontal flip (per-sample mask) ---
    flip = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)

    # --- random translation via affine_grid / grid_sample ---
    if max_shift_px > 0:
        # translation magnitude in normalised grid coordinates ([-1,1] = half size)
        max_norm = 2.0 * max_shift_px / w
        tx = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
        ty = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
        theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear",
                          padding_mode="reflection", align_corners=False)

    # --- brightness / contrast jitter (global per image) ---
    brightness = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = contrast * (x - mean) + mean + (brightness - 1.0)
    return x.clamp(0.0, 1.0)
