"""
Run inference with a trained Method 1 model and write a submission CSV that
matches sample_submission.csv exactly (header `id,label`, 7,178 rows).

Examples
--------
  cd <repo root>
  python methods/01_cnn_baseline/predict.py                       # plain
  python methods/01_cnn_baseline/predict.py --tta                 # flip TTA
  python methods/01_cnn_baseline/predict.py --tag best --tta      # named ckpt

Output: methods/01_cnn_baseline/submissions/submission.csv (or --out PATH).
The script verifies the output against test.csv / sample_submission.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (CLASSES, IDX_TO_CLS, SAMPLE_SUBMISSION, TEST_CSV,
                     FERTensorDataset, load_test, set_all_seeds)
from model import build_model

SUBMISSIONS_DIR = HERE / "submissions"
CKPT_DIR = HERE / "checkpoints"


@torch.no_grad()
def predict_probs(model, images_tensor: torch.Tensor, mean: float, std: float,
                  device, batch_size: int = 1024, flip: bool = False):
    """Return softmax probabilities [N,7]. flip=True uses horizontal-flipped input."""
    model.eval()
    out = []
    for i in range(0, len(images_tensor), batch_size):
        xb = images_tensor[i:i + batch_size].to(device)
        if flip:
            xb = xb.flip(-1)
        xb = (xb - mean) / std
        out.append(F.softmax(model(xb), dim=1).cpu())
    return torch.cat(out, dim=0).numpy()


def verify_submission(path: Path) -> None:
    """Assert the submission structurally matches sample_submission.csv."""
    sub = pd.read_csv(path)
    sample = pd.read_csv(SAMPLE_SUBMISSION)
    test = pd.read_csv(TEST_CSV)

    assert list(sub.columns) == ["id", "label"], f"bad columns: {list(sub.columns)}"
    assert len(sub) == len(sample) == len(test) == 7178, f"bad row count: {len(sub)}"
    assert set(sub["label"]).issubset(set(CLASSES)), \
        f"invalid labels: {set(sub['label']) - set(CLASSES)}"
    assert list(sub["id"]) == list(test["id"]) == list(sample["id"]), \
        "id order does not match test.csv / sample_submission.csv"
    assert sub["label"].notna().all() and (sub["label"] != "").all(), "missing labels"
    print("  format check PASSED: header id,label | 7178 rows | valid labels | "
          "id order matches sample_submission.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="path to .pt (default: checkpoints/<tag>.pt)")
    ap.add_argument("--tag", type=str, default="best")
    ap.add_argument("--out", type=str, default=str(SUBMISSIONS_DIR / "submission.csv"))
    ap.add_argument("--tta", action="store_true",
                    help="average softmax with horizontal-flipped copy")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    ckpt_path = Path(args.checkpoint) if args.checkpoint else CKPT_DIR / f"{args.tag}.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    mean, std = ckpt["mean"], ckpt["std"]
    model = build_model().to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded {ckpt_path} (val_acc={ckpt.get('val_acc', float('nan')):.4f} "
          f"val_f1={ckpt.get('val_f1', float('nan')):.4f})")

    images, ids = load_test()
    ds = FERTensorDataset(images, None)
    x = ds.x  # [N,1,48,48] in [0,1], held in RAM
    print(f"Test images: {len(x)}")

    probs = predict_probs(model, x, mean, std, device)
    if args.tta:
        probs_flip = predict_probs(model, x, mean, std, device, flip=True)
        probs = 0.5 * (probs + probs_flip)
        print("TTA: averaged softmax with horizontal-flipped copy")

    pred_labels = [IDX_TO_CLS[i] for i in probs.argmax(axis=1)]
    sub = pd.DataFrame({"id": ids, "label": pred_labels})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    verify_submission(out_path)

    print(f"\nWrote submission -> {out_path}")
    print("Prediction class distribution:")
    print(sub["label"].value_counts().reindex(CLASSES).fillna(0).astype(int)
          .to_string())


if __name__ == "__main__":
    main()
