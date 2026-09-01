"""
Data loading + fast tensor augmentation for Method 3 (ResNet + CBAM).

Self-contained (does NOT import from other method folders), so the folder can
be run / copied on its own.

* Images are 48x48 grayscale; ImageNet backbones expect 3 channels, so the
  grayscale channel is replicated to RGB at load time.
* All images are held in RAM.
* Augmentation is vectorised over whole batches (random horizontal flip,
  random translation via grid_sample, brightness/contrast jitter). It uses
  ``padding_mode="border"`` so it works on CUDA, CPU **and Apple MPS**
  (MPS grid_sample does not support "reflection").
* Uses the SAME fixed stratified 90/10 split (seed 42) as Methods 1 & 2 so
  local-validation numbers are directly comparable.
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

# Standard ImageNet normalisation (backbone is pretrained on ImageNet).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def select_device() -> torch.device:
    """Return the best available device: cuda > mps (Apple Silicon) > cpu."""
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
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_images(folder: Path, ids: list[str]) -> np.ndarray:
    """Load ids into a uint8 array (N, 48, 48)."""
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
    """Return (train_idx, val_idx); stratified, cached (identical across methods)."""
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
    """Inverse-frequency weights normalised to mean 1 (rare class -> larger)."""
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    w = counts.sum() / (len(CLASSES) * counts)
    return w.astype(np.float32)


class FERTensorDataset(Dataset):
    """Serves float tensors in [0,1] of shape [3,48,48] (gray replicated to RGB)."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray | None,
                 indices: np.ndarray | None = None):
        x = images_uint8 if indices is None else images_uint8[indices]
        t = torch.from_numpy(x.astype(np.float32) / 255.0)  # [N,48,48]
        self.x = t.unsqueeze(1).repeat(1, 3, 1, 1)          # [N,3,48,48]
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


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """ImageNet mean/std normalisation for a [B,3,H,W] 0..1 tensor."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment_batch(x: torch.Tensor, max_shift_px: int = 4) -> torch.Tensor:
    """
    Vectorised, grayscale-safe augmentation on a [B,3,H,W] 0..1 batch:
      * random horizontal flip per sample
      * random translation (grid_sample; ``border`` padding -> safe on CPU/MPS/CUDA)
      * random global brightness (additive) / contrast (multiplicative) jitter
    """
    import torch.nn.functional as F

    b = x.size(0)
    flip = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)

    if max_shift_px > 0:
        max_norm = 2.0 * max_shift_px / x.size(-1)
        tx = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
        ty = (torch.rand(b, device=x.device) * 2 - 1) * max_norm
        theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        # padding_mode="border" is supported on CPU/CUDA/MPS (unlike "reflection").
        x = F.grid_sample(x, grid, mode="bilinear",
                          padding_mode="border", align_corners=False)

    brightness = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = contrast * (x - mean) + mean + (brightness - 1.0)
    return x.clamp(0.0, 1.0)
