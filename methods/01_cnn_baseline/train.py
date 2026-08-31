"""
Train Method 1 — compact from-scratch ResNet for FER.

Example
-------
  cd <repo root>
  python methods/01_cnn_baseline/train.py --epochs 30 --batch-size 256

Outputs
-------
  checkpoints/best.pt   best model by validation accuracy
  results.json          per-epoch + best val accuracy / macro-F1

Notes
-----
* All images live in RAM; augmentation is vectorised over whole batches
  (flip + translation + brightness/contrast) in ``dataset.augment_batch``.
* Fixed stratified 90/10 split (seed 42), cached to split_indices.npz.
* Class-weighted cross-entropy by default (handles the 16.5:1 imbalance);
  focal loss with ``--loss focal``.
* Reproducible: seeds python/numpy/torch/cudnn.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (CLASSES, SEED, FERTensorDataset, augment_batch,
                     class_weights, compute_mean_std, load_train, make_split,
                     set_all_seeds)
from model import build_model

CKPT_DIR = HERE / "checkpoints"


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def focal_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
               gamma: float = 2.0) -> torch.Tensor:
    """Multiclass focal loss (emphasises hard / rare examples)."""
    logp = torch.log_softmax(logits, dim=1)
    p = logp.exp()
    logp_t = logp.gather(1, target.view(-1, 1)).squeeze(1)
    p_t = p.gather(1, target.view(-1, 1)).squeeze(1)
    w_t = weight[target]
    return (-w_t * (1 - p_t) ** gamma * logp_t).mean()


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def normalize(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Epoch
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, mean, std, train: bool,
              optimizer=None, sched=None, clip: float = 1.0):
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    all_pred, all_true = [], []

    with torch.enable_grad() if train else torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if train:
                xb = augment_batch(xb)
                optimizer.zero_grad()
            xb = normalize(xb, mean, std)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                if sched is not None:
                    sched.step()
            total_loss += loss.item() * xb.size(0)
            n += xb.size(0)
            all_pred.append(logits.argmax(1).detach().cpu().numpy())
            all_true.append(yb.detach().cpu().numpy())

    pred = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    return (total_loss / n,
            float(accuracy_score(true, pred)),
            float(f1_score(true, pred, labels=range(len(CLASSES)),
                           average="macro", zero_division=0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", type=str, default="best")
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"Device: {device} | torch threads: {torch.get_num_threads()}")

    # ---------------- data ----------------
    print("Loading training images into RAM ...")
    t0 = time.time()
    images, labels, _ = load_train()
    print(f"  {len(images)} images in {time.time()-t0:.1f}s")

    mean, std = compute_mean_std(images)
    print(f"  normalisation mean={mean:.4f} std={std:.4f}")

    split_path = HERE / "split_indices.npz"
    train_idx, val_idx = make_split(labels, seed=args.seed, cache_path=split_path)
    print(f"  split: {len(train_idx)} train / {len(val_idx)} val "
          f"(stratified, seed {args.seed})")

    train_ds = FERTensorDataset(images, labels, train_idx)
    val_ds = FERTensorDataset(images, labels, val_idx)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False,
                            num_workers=0, pin_memory=pin)

    # ---------------- model / loss / optim ----------------
    model = build_model(dropout=args.dropout).to(device)
    print(f"Model: MiniResNet  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    weights = torch.tensor(class_weights(labels), device=device)
    print("  class weights:", {CLASSES[i]: round(float(weights[i]), 2)
                               for i in range(len(CLASSES))})
    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=args.label_smoothing)
    else:
        criterion = lambda lo, y: focal_loss(lo, y, weights, args.focal_gamma)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=args.warmup_frac)

    # ---------------- train loop ----------------
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc, best_f1, best_epoch = -1.0, -1.0, -1
    history = []
    print(f"Training {args.epochs} epochs ...\n")
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, mean, std, train=True,
            optimizer=optimizer, sched=sched)
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, mean, std, train=False)
        print(f"epoch {epoch:3d}/{args.epochs} | "
              f"train loss {tr_loss:.3f} acc {tr_acc:.4f} f1 {tr_f1:.4f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.4f} f1 {va_f1:.4f} | "
              f"{time.time()-te:.1f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "train_acc": tr_acc, "train_f1": tr_f1,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_acc > best_acc:
            best_acc, best_f1, best_epoch = va_acc, va_f1, epoch
            torch.save({"model_state": model.state_dict(),
                        "args": vars(args), "mean": mean, "std": std,
                        "val_acc": va_acc, "val_f1": va_f1,
                        "classes": CLASSES}, CKPT_DIR / f"{args.tag}.pt")
            print(f"  -> saved best (val_acc {va_acc:.4f}) "
                  f"checkpoints/{args.tag}.pt", flush=True)

    summary = {"best_val_acc": best_acc, "best_val_macro_f1": best_f1,
               "best_epoch": best_epoch,
               "params": sum(p.numel() for p in model.parameters()),
               "config": vars(args), "history": history}
    with open(HERE / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE. Best val_acc={best_acc:.4f} macro_f1={best_f1:.4f} "
          f"at epoch {best_epoch}. -> results.json / checkpoints/{args.tag}.pt")


if __name__ == "__main__":
    main()
