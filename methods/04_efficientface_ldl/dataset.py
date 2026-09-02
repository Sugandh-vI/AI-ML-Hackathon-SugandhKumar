"""
Data loading + GENTLE augmentation for Method 4 (EfficientFace-style lightweight
net + Label Distribution Learning / LDL).

Self-contained (no imports from other method folders).

Design choices, grounded in the task
------------------------------------
* **1-channel grayscale, trained from scratch.** Method 4 uses no pretrained
  ImageNet backbone (EfficientFace is trained from scratch), so we keep the
  native single channel and normalise with **dataset-computed** mean/std (not
  ImageNet stats, which assume 3-channel RGB).
* **Gentle augmentation only.** At 48x48 the whole face is ~48 px across, so we
  avoid large random crops, cutout / random-erasing and heavy geometric warps
  (they erase the eyes/mouth/brow that separate the hard classes). We use:
  horizontal flip, small rotation (+/-10 deg), small translation (+/-3 px),
  mild brightness/contrast jitter. All are grayscale-safe and MPS-safe
  (grid_sample with padding_mode="border", which works on CPU/CUDA/MPS).
* Same fixed stratified 90/10 split (seed 42) as Methods 1/2/3, so validation
  numbers are directly comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "train"
TEST_DIR = REPO_ROOT / "test"
TRAIN_CSV = REPO_ROOT / "train.csv"
TEST_CSV = REPO_ROOT / "test.csv"
SAMPLE_SUBMISSION = REPO_ROOT / "sample_submission.csv"

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLS = {i: c for i, c in enumerate(CLASSES)}

VAL_FRACTION = 0.10
SEED = 42


def select_device() -> torch.device:
    """Best available device: cuda > mps (Apple Silicon) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int = SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_images(folder: Path, ids: list[str]) -> np.ndarray:
    out = np.empty((len(ids), 48, 48), dtype=np.uint8)
    for i, name in enumerate(ids):
        img = Image.open(folder / name)
        if img.mode != "L":
            img = img.convert("L")
        out[i] = np.asarray(img.resize((48, 48)), dtype=np.uint8)
    return out


def load_train():
    df = pd.read_csv(TRAIN_CSV)
    ids = df["id"].tolist()
    labels = np.array([CLS_TO_IDX[c] for c in df["label"]], dtype=np.int64)
    return _load_images(TRAIN_DIR, ids), labels, ids


def load_test():
    df = pd.read_csv(TEST_CSV)
    ids = df["id"].tolist()
    return _load_images(TEST_DIR, ids), ids


def make_split(labels: np.ndarray, seed: int = SEED,
               val_frac: float = VAL_FRACTION, cache_path=None):
    """Stratified 90/10 split, cached (identical algorithm/seed to other methods)."""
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


def class_weights(labels: np.ndarray) -> np.ndarray:
    """Inverse-frequency class weights normalised to mean 1."""
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    w = counts.sum() / (len(CLASSES) * counts)
    return w.astype(np.float32)


def compute_mean_std(images_uint8: np.ndarray) -> tuple[float, float]:
    x = images_uint8.astype(np.float32) / 255.0
    return float(x.mean()), float(x.std())


class FERTensorDataset(Dataset):
    """Serves float tensors in [0,1] of shape [1,48,48] (single grayscale)."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray | None,
                 indices: np.ndarray | None = None):
        x = images_uint8 if indices is None else images_uint8[indices]
        self.x = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)  # [N,1,48,48]
        self.labels = None
        if labels is not None:
            y = labels if indices is None else labels[indices]
            self.labels = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        if self.labels is None:
            return self.x[i]
        return self.x[i], int(self.labels[i])


def normalize(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return (x - mean) / std


def augment_batch(x: torch.Tensor, max_rot_deg: float = 10.0,
                  max_shift_px: int = 3) -> torch.Tensor:
    """
    GENTLE, grayscale-safe augmentation on a [B,1,H,W] 0..1 batch.

      * random horizontal flip (per sample)
      * random rotation +/- ``max_rot_deg`` (default 10 deg)
      * random translation +/- ``max_shift_px`` px (default 3 of 48)
      * mild global brightness / contrast jitter

    Rotation+translation are applied together with one affine_grid/grid_sample
    (padding_mode="border" -> supported on CPU/CUDA/MPS). No crops / erasing.
    """
    import torch.nn.functional as F

    b = x.size(0)

    # horizontal flip
    flip = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)

    # rotation + translation via a single affine transform
    ang = (torch.rand(b, device=x.device) * 2 - 1) * (max_rot_deg * np.pi / 180.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    max_norm = 2.0 * max_shift_px / x.size(-1)
    tx = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
    ty = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                      align_corners=False)

    # mild brightness / contrast
    brightness = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = contrast * (x - mean) + mean + (brightness - 1.0)
    return x.clamp(0.0, 1.0)
