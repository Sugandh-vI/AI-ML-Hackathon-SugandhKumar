"""
Train Method 3 — ResNet (18/34) + CBAM attention for FER.

Examples
--------
  # Apple Silicon (M-series) — uses MPS automatically:
  python methods/03_resnet_cbam/train.py --model resnet18 --epochs 30 --pretrained
  # NVIDIA GPU — uses CUDA automatically; CPU fallback otherwise.

  # Larger backbone:
  python methods/03_resnet_cbam/train.py --model resnet34 --epochs 30 --pretrained

  # Offline / firewalled machine (random init; still runs end-to-end):
  python methods/03_resnet_cbam/train.py --epochs 5 --no-pretrained

  # Fast smoke test (a few batches, no full epoch):
  python methods/03_resnet_cbam/train.py --no-pretrained --warmup-epochs 0 \
      --epochs 1 --max-batches 3

Outputs checkpoints/best.pt and results.json (same schema as Methods 1 & 2).
"""

from __future__ import annotations

import argparse
import json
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
                     select_device, set_all_seeds)
from model import build_model

CKPT_DIR = HERE / "checkpoints"


def focal_loss(logits, target, weight, gamma=2.0):
    logp = torch.log_softmax(logits, dim=1)
    p = logp.exp()
    logp_t = logp.gather(1, target.view(-1, 1)).squeeze(1)
    p_t = p.gather(1, target.view(-1, 1)).squeeze(1)
    return (-weight[target] * (1 - p_t) ** gamma * logp_t).mean()


def run_epoch(model, loader, criterion, device, train, optimizer=None,
              sched=None, clip=1.0, max_batches=0):
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    with torch.enable_grad() if train else torch.no_grad():
        for bi, (xb, yb) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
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
    ap.add_argument("--model", default="resnet18",
                    help="any timm resnet, e.g. resnet18 / resnet34 / resnet50")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="LR for pretrained backbone params")
    ap.add_argument("--head-lr", type=float, default=3e-3,
                    help="LR for new params (stem conv, CBAM, classifier head)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--warmup-epochs", type=int, default=1,
                    help="freeze pretrained backbone stages for this many epochs")
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="smoke-test only: cap batches per epoch (0 = full epoch)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="best")
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    print(f"Device: {device} | backbone: {args.model} | pretrained: {args.pretrained}")

    print("Loading training images ...")
    t0 = time.time()
    images, labels, _ = load_train()
    print(f"  {len(images)} images in {time.time()-t0:.1f}s")

    split_path = HERE / "split_indices.npz"
    train_idx, val_idx = make_split(labels, seed=args.seed, cache_path=split_path)
    print(f"  split: {len(train_idx)} train / {len(val_idx)} val (stratified, seed {args.seed})")

    pin = device.type == "cuda"
    train_loader = DataLoader(FERTensorDataset(images, labels, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(FERTensorDataset(images, labels, val_idx),
                            batch_size=512, shuffle=False,
                            num_workers=0, pin_memory=pin)

    model, feat_dim = build_model(
        args.model, pretrained=args.pretrained, dropout=args.dropout)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_new = sum(p.numel() for p in model.parameters() if getattr(p, "is_new", False))
    print(f"Model: ResNet+CBAM  params={n_params/1e6:.2f}M "
          f"(new/scratch {n_new/1e6:.2f}M, pretrained {(n_params-n_new)/1e6:.2f}M)")

    weights = torch.tensor(class_weights(labels), device=device)
    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=args.label_smoothing)
    else:
        criterion = lambda lo, y: focal_loss(lo, y, weights)

    # ---- differential LR: pretrained backbone vs new (stem conv/CBAM/head) ----
    backbone_params, new_params = [], []
    for p in model.parameters():
        (new_params if getattr(p, "is_new", False) else backbone_params).append(p)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": new_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    steps = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.head_lr], epochs=args.epochs,
        steps_per_epoch=steps, pct_start=0.1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc, best_f1, best_epoch = -1.0, -1.0, -1
    history = []

    # ---- warm-up: freeze pretrained backbone stages, train stem/CBAM/head ----
    warmup = min(args.warmup_epochs, args.epochs)
    if warmup > 0:
        for p in backbone_params:
            p.requires_grad = False
        print(f"Warm-up: pretrained backbone frozen for {warmup} epoch(s) ...")

    for epoch in range(1, args.epochs + 1):
        if epoch == warmup + 1 and warmup > 0:
            for p in backbone_params:
                p.requires_grad = True
            print("Unfreezing pretrained backbone for full fine-tuning ...")
        te = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, True, optimizer, sched,
            max_batches=args.max_batches)
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, False,
            max_batches=args.max_batches)
        phase = "warm" if epoch <= warmup else "full"
        print(f"[{phase}] epoch {epoch:3d}/{args.epochs} | "
              f"train acc {tr_acc:.4f} f1 {tr_f1:.4f} | "
              f"val acc {va_acc:.4f} f1 {va_f1:.4f} | {time.time()-te:.1f}s",
              flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "train_f1": tr_f1, "val_loss": va_loss,
                        "val_acc": va_acc, "val_f1": va_f1})
        # don't let a truncated smoke run overwrite a real checkpoint
        if va_acc > best_acc and not args.max_batches:
            best_acc, best_f1, best_epoch = va_acc, va_f1, epoch
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "val_acc": va_acc, "val_f1": va_f1, "classes": CLASSES,
                        "model_name": args.model, "new_ids_note":
                        "checkpoint holds full state; load with pretrained=False"},
                       CKPT_DIR / f"{args.tag}.pt")
            print(f"  -> saved best (val_acc {va_acc:.4f})", flush=True)

    if not args.max_batches:
        with open(HERE / "results.json", "w") as f:
            json.dump({"best_val_acc": best_acc, "best_val_macro_f1": best_f1,
                       "best_epoch": best_epoch, "params": n_params,
                       "config": vars(args), "history": history}, f, indent=2)
        print(f"\nDONE. Best val_acc={best_acc:.4f} macro_f1={best_f1:.4f} "
              f"at epoch {best_epoch}.")
    else:
        print(f"\nSMOKE TEST OK ({args.max_batches} batches/epoch). No checkpoint written.")


if __name__ == "__main__":
    main()
