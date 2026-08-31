"""
Train Method 2 — fine-tune a pretrained timm backbone (default resnet18) for FER.

Examples
--------
  # full fine-tune (downloads ImageNet weights on first run; use a GPU)
  python methods/02_resnet_timm/train.py --epochs 25 --pretrained

  # offline / firewalled machine: random-init fallback (still runs end-to-end)
  python methods/02_resnet_timm/train.py --epochs 5 --no-pretrained

  # bigger backbone
  python methods/02_resnet_timm/train.py --model resnet50 --epochs 25 --pretrained

Outputs checkpoints/best.pt and results.json (same schema as Method 1).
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
                     class_weights, load_train, make_split, normalize_imagenet,
                     set_all_seeds)
from model import build_model

CKPT_DIR = HERE / "checkpoints"


def focal_loss(logits, target, weight, gamma=2.0):
    logp = torch.log_softmax(logits, dim=1)
    p = logp.exp()
    logp_t = logp.gather(1, target.view(-1, 1)).squeeze(1)
    p_t = p.gather(1, target.view(-1, 1)).squeeze(1)
    return (-weight[target] * (1 - p_t) ** gamma * logp_t).mean()


def run_epoch(model, loader, criterion, device, train, optimizer=None,
              sched=None, clip=1.0):
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    with torch.enable_grad() if train else torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                xb = augment_batch(xb)
                optimizer.zero_grad()
            xb = normalize_imagenet(xb)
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
            preds.append(logits.argmax(1).detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())
    pred, true = np.concatenate(preds), np.concatenate(trues)
    return (total_loss / n,
            float(accuracy_score(true, pred)),
            float(f1_score(true, pred, labels=range(len(CLASSES)),
                           average="macro", zero_division=0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--warmup-epochs", type=int, default=1,
                    help="train only the new head for this many epochs first")
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="best")
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"Device: {device} | threads: {torch.get_num_threads()} | "
          f"backbone: {args.model} | pretrained: {args.pretrained}")

    print("Loading training images ...")
    t0 = time.time()
    images, labels, _ = load_train()
    print(f"  {len(images)} images in {time.time()-t0:.1f}s")

    split_path = HERE / "split_indices.npz"
    train_idx, val_idx = make_split(labels, seed=args.seed, cache_path=split_path)
    print(f"  split: {len(train_idx)} train / {len(val_idx)} val")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(FERTensorDataset(images, labels, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(FERTensorDataset(images, labels, val_idx),
                            batch_size=512, shuffle=False,
                            num_workers=0, pin_memory=pin)

    model = build_model(args.model, pretrained=args.pretrained,
                        dropout=args.dropout).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    weights = torch.tensor(class_weights(labels), device=device)
    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=args.label_smoothing)
    else:
        criterion = lambda lo, y: focal_loss(lo, y, weights)

    # differential learning rates: higher LR for the new head, lower for backbone
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.head_lr], epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc, best_f1, best_epoch = -1.0, -1.0, -1
    history = []

    # --- head warm-up: freeze backbone for the first warmup epochs ---
    warmup = min(args.warmup_epochs, args.epochs)
    if warmup > 0:
        for p in backbone_params:
            p.requires_grad = False
        print(f"Warm-up: training head only for {warmup} epoch(s) ...")

    for epoch in range(1, args.epochs + 1):
        if epoch == warmup + 1 and warmup > 0:
            for p in backbone_params:
                p.requires_grad = True
            print("Unfreezing backbone for full fine-tuning ...")
        te = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, device,
                                           True, optimizer, sched)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device, False)
        phase = "head" if epoch <= warmup else "full "
        print(f"[{phase}] epoch {epoch:3d}/{args.epochs} | "
              f"train acc {tr_acc:.4f} f1 {tr_f1:.4f} | "
              f"val acc {va_acc:.4f} f1 {va_f1:.4f} | {time.time()-te:.1f}s",
              flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "train_f1": tr_f1, "val_loss": va_loss,
                        "val_acc": va_acc, "val_f1": va_f1})
        if va_acc > best_acc:
            best_acc, best_f1, best_epoch = va_acc, va_f1, epoch
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "val_acc": va_acc, "val_f1": va_f1, "classes": CLASSES,
                        "model_name": args.model}, CKPT_DIR / f"{args.tag}.pt")
            print(f"  -> saved best (val_acc {va_acc:.4f})", flush=True)

    with open(HERE / "results.json", "w") as f:
        json.dump({"best_val_acc": best_acc, "best_val_macro_f1": best_f1,
                   "best_epoch": best_epoch,
                   "params": sum(p.numel() for p in model.parameters()),
                   "config": vars(args), "history": history}, f, indent=2)
    print(f"\nDONE. Best val_acc={best_acc:.4f} macro_f1={best_f1:.4f} "
          f"at epoch {best_epoch}.")


if __name__ == "__main__":
    main()
