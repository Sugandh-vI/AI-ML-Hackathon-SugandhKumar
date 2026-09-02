"""
Inference for Method 3 (ResNet + CBAM) — write ONE submission CSV.

Output (single file): methods/03_resnet_cbam/submissions/submission_resnet_cbam.csv

Horizontal-flip TTA is ON by default (it gave a small, consistent boost on
Method 1's held-out validation and is a standard, cheap FER technique). Use
``--no-tta`` only to ablate; the output path is the same regardless.

Examples
--------
  python methods/03_resnet_cbam/predict.py                 # flip-TTA (default)
  python methods/03_resnet_cbam/predict.py --checkpoint path/to/best.pt
  python methods/03_resnet_cbam/predict.py --no-tta        # ablation only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (CLASSES, IDX_TO_CLS, SAMPLE_SUBMISSION, TEST_CSV,
                     FERTensorDataset, load_test, normalize_imagenet,
                     select_device, set_all_seeds)
from model import build_model

CKPT_DIR = HERE / "checkpoints"
OUT_PATH = HERE / "submissions" / "submission_resnet_cbam.csv"


@torch.no_grad()
def predict_probs(model, x, device, batch_size=128, flip=False):
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(device)
        if flip:
            xb = xb.flip(-1)
        xb = normalize_imagenet(xb)
        out.append(F.softmax(model(xb), dim=1).cpu())
    return torch.cat(out, 0).numpy()


def verify_submission(path: Path):
    sub = pd.read_csv(path)
    sample = pd.read_csv(SAMPLE_SUBMISSION)
    test = pd.read_csv(TEST_CSV)
    assert list(sub.columns) == ["id", "label"], f"bad columns: {list(sub.columns)}"
    assert len(sub) == len(sample) == len(test) == 7178, f"bad rows: {len(sub)}"
    assert set(sub["label"]).issubset(set(CLASSES)), \
        f"invalid labels: {set(sub['label']) - set(CLASSES)}"
    assert list(sub["id"]) == list(test["id"]) == list(sample["id"]), \
        "id order mismatch vs test.csv / sample_submission.csv"
    assert sub["label"].notna().all() and (sub["label"] != "").all(), "missing labels"
    print("  format check PASSED: id,label | 7178 rows | valid labels | "
          "id order matches sample_submission.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default="best")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--tta", dest="tta", action="store_true", default=True)
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = select_device()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else CKPT_DIR / f"{args.tag}.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", ckpt.get("args", {}).get("model", "resnet18"))
    # weights are fully stored in the checkpoint -> no download at inference
    model, _ = build_model(model_name, pretrained=False)
    model = model.to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded {ckpt_path} ({model_name}; "
          f"val_acc={ckpt.get('val_acc', float('nan')):.4f} "
          f"val_f1={ckpt.get('val_f1', float('nan')):.4f}) | device={device}")

    images, ids = load_test()
    x = FERTensorDataset(images, None).x
    print(f"Test images: {len(x)} | TTA: {'horizontal-flip ON' if args.tta else 'OFF'}")

    probs = predict_probs(model, x, device)
    if args.tta:
        probs = 0.5 * (probs + predict_probs(model, x, device, flip=True))

    labels = [IDX_TO_CLS[i] for i in probs.argmax(1)]
    sub = pd.DataFrame({"id": ids, "label": labels})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    verify_submission(out_path)

    print(f"\nWrote submission -> {out_path}")
    print(sub["label"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
