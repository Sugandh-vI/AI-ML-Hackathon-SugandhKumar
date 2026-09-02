"""
Train Method 3 — ResNet (18/34) + CBAM attention for FER  (STABILITY-FIXED).

What was fixed vs the previous version
--------------------------------------
The earlier run collapsed to ~1.5% val acc the instant the backbone "unfroze"
at epoch 2 and flat-lined for the rest of training. Root causes:

  1. The freeze-warm-up set ``requires_grad=False`` on the pretrained backbone
     but kept ``model.train()`` active, so **BatchNorm layers kept updating
     their running stats while frozen** — using garbage activations from the
     freshly-random stem. Those (pretrained) running stats were overwritten,
     so when the backbone unfroze it sat on corrupted BNs and collapsed.
     ``requires_grad=False`` does NOT stop BN running-stat updates; only
     ``eval()`` does.
  2. ``OneCycleLR`` kept stepping during the frozen warm-up, so the backbone
     hit an abrupt, already-ramped LR the moment it unfroze.
  3. No gradient clipping / NaN guard, so a divergence went undetected and
     the run silently burned through 28 dead epochs.

The fix (mirroring the stable Method 4 recipe):
  * **No freeze/unfreeze at all.** Every weight is fine-tuned together from
    epoch 1, with differential LR (pretrained backbone low; new stem/CBAM/head
    high). This removes the broken transition entirely.
  * **Smooth LR:** linear warm-up over the first ~1 epoch then cosine decay
    for BOTH param groups — never an abrupt jump.
  * **Gradient clipping** (norm 1.0) every step.
  * **Hard abort** on NaN/inf loss or an order-of-magnitude epoch-loss spike
    (``TrainingInstabilityError``), plus raw loss logged every epoch and for
    the first few batches, so a divergence fails fast and loud.
  * The FER 3x3 stem is initialised from the pretrained 7x7 conv (see model.py)
    instead of randomly.

Examples
--------
  python methods/03_resnet_cbam/train.py --model resnet18 --epochs 30 --pretrained
  python methods/03_resnet_cbam/train.py --model resnet34 --epochs 30 --pretrained
  python methods/03_resnet_cbam/train.py --no-pretrained --max-batches 5   # smoke
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (CLASSES, SEED, FERTensorDataset, augment_batch,
                     class_weights, load_train, make_split, normalize_imagenet,
                     select_device, set_all_seeds)
from model import build_model

CKPT_DIR = HERE / "checkpoints"

# Hard ceiling on cross-entropy (ln7 ~= 1.95; well above this == divergence).
LOSS_CEILING = 12.0


class TrainingInstabilityError(RuntimeError):
    pass


def check_finite(loss: torch.Tensor, batch: int) -> None:
    if not torch.isfinite(loss):
        raise TrainingInstabilityError(
            f"non-finite loss (NaN/inf) at batch {batch}. Aborting — lower the LR.")


def check_epoch_spike(prev: float, cur: float, factor: float = 10.0) -> None:
    if (math.isfinite(prev) and math.isfinite(cur)
            and cur > prev * factor and cur > 2.0):
        raise TrainingInstabilityError(
            f"loss spiked {prev:.3f} -> {cur:.3f} (>{factor}x) between epochs. "
            f"Aborting instead of training on a diverged model.")


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    """Linear warm-up then cosine decay — smooth, never jumps."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, p)))


def set_lr(optimizer, lrs) -> None:
    for g, lr in zip(optimizer.param_groups, lrs):
        g["lr"] = lr


def focal_loss(logits, target, weight, gamma=2.0):
    logp = torch.log_softmax(logits, dim=1)
    p = logp.exp()
    logp_t = logp.gather(1, target.view(-1, 1)).squeeze(1)
    p_t = p.gather(1, target.view(-1, 1)).squeeze(1)
    return (-weight[target] * (1 - p_t) ** gamma * logp_t).mean()


def run_epoch(model, loader, criterion, device, train, optimizer=None,
              step=(0, 0), base_lrs=(1e-4, 1e-3), warmup=100, clip=1.0,
              max_batches=0):
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    gstep, total_steps = step

    with torch.enable_grad() if train else torch.no_grad():
        for bi, (xb, yb) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            xb, yb = xb.to(device), yb.to(device)
            if train:
                xb = augment_batch(xb)
                lr_backbone = cosine_lr(gstep, total_steps, base_lrs[0], warmup)
                lr_new = cosine_lr(gstep, total_steps, base_lrs[1], warmup)
                set_lr(optimizer, [lr_backbone, lr_new])
                optimizer.zero_grad()
            xb = normalize_imagenet(xb)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                check_finite(loss, bi)
                # absolute divergence guard: a healthy FER cross-entropy is
                # ~0.5-3 (ln7 ~= 1.95); well above that the run has blown up.
                if bi >= 3 and float(loss.detach()) > LOSS_CEILING:
                    raise TrainingInstabilityError(
                        f"loss {float(loss):.3f} exceeded ceiling {LOSS_CEILING} "
                        f"at batch {bi} — diverging (LR too high?). Aborting.")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)  # always clip
                optimizer.step()
                gstep += 1
            total_loss += loss.item() * xb.size(0)
            n += xb.size(0)
            preds.append(logits.argmax(1).detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())
            if train and bi < 6:
                print(f"    batch {bi:2d} lr_bb={optimizer.param_groups[0]['lr']:.2e} "
                      f"lr_new={optimizer.param_groups[1]['lr']:.2e} "
                      f"loss={loss.item():.4f}", flush=True)

    pred, true = np.concatenate(preds), np.concatenate(trues)
    return (total_loss / n,
            float(accuracy_score(true, pred)),
            float(f1_score(true, pred, labels=range(len(CLASSES)),
                           average="macro", zero_division=0)),
            gstep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18",
                    help="any timm resnet, e.g. resnet18 / resnet34 / resnet50")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="max LR for pretrained backbone params")
    ap.add_argument("--head-lr", type=float, default=1e-3,
                    help="max LR for new params (stem conv, CBAM, head)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--warmup-frac", type=float, default=0.05,
                    help="fraction of total steps used for LR warm-up (~1 epoch)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="smoke test: cap batches per epoch (0 = full epoch)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="best")
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    print(f"Device: {device} | backbone: {args.model} | pretrained: {args.pretrained}")
    print("Recipe: full fine-tune from epoch 1 (NO freeze/unfreeze), warmup+cosine "
          "LR, grad clipping, NaN/spike abort.")

    print("Loading training images ...")
    t0 = time.time()
    images, labels, _ = load_train()
    print(f"  {len(images)} images in {time.time()-t0:.1f}s")

    split_path = HERE / "split_indices.npz"
    train_idx, val_idx = make_split(labels, seed=args.seed, cache_path=split_path)
    print(f"  split: {len(train_idx)} train / {len(val_idx)} val")

    pin = device.type == "cuda"
    train_loader = DataLoader(FERTensorDataset(images, labels, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    # large val batch on real hardware; smaller if the user picks a small batch
    val_bs = max(256, args.batch_size)
    val_loader = DataLoader(FERTensorDataset(images, labels, val_idx),
                            batch_size=val_bs, shuffle=False, num_workers=0,
                            pin_memory=pin)

    model, feat_dim = build_model(
        args.model, pretrained=args.pretrained, dropout=args.dropout)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_new = sum(p.numel() for p in model.parameters() if getattr(p, "is_new", False))
    print(f"Model: ResNet+CBAM  params={n_params/1e6:.2f}M "
          f"(new {n_new/1e6:.2f}M, pretrained {(n_params-n_new)/1e6:.2f}M)")

    weights = torch.tensor(class_weights(labels), device=device)
    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=args.label_smoothing)
    else:
        criterion = lambda lo, y: focal_loss(lo, y, weights)

    # differential LR groups (no param is frozen — all train from epoch 1)
    backbone_params, new_params = [], []
    for p in model.parameters():
        (new_params if getattr(p, "is_new", False) else backbone_params).append(p)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": new_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    total_steps = max(1, args.epochs * len(train_loader))
    warmup = max(1, int(total_steps * args.warmup_frac))
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc, best_f1, best_epoch = -1.0, -1.0, -1
    history = []
    gstep = 0
    prev_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tr_loss, tr_acc, tr_f1, gstep = run_epoch(
            model, train_loader, criterion, device, True, optimizer,
            step=(gstep, total_steps), base_lrs=(args.lr, args.head_lr),
            warmup=warmup, clip=args.clip, max_batches=args.max_batches)
        check_epoch_spike(prev_loss, tr_loss)
        prev_loss = tr_loss
        va_loss, va_acc, va_f1, _ = run_epoch(
            model, val_loader, criterion, device, False,
            max_batches=args.max_batches)
        print(f"epoch {epoch:3d}/{args.epochs} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | "
              f"{time.time()-te:.1f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_acc > best_acc and not args.max_batches:
            best_acc, best_f1, best_epoch = va_acc, va_f1, epoch
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "val_acc": va_acc, "val_f1": va_f1, "classes": CLASSES,
                        "model_name": args.model}, CKPT_DIR / f"{args.tag}.pt")
            print(f"  -> saved best (val_acc {va_acc:.4f})", flush=True)

    if not args.max_batches:
        with open(HERE / "results.json", "w") as f:
            json.dump({"best_val_acc": best_acc, "best_val_macro_f1": best_f1,
                       "best_epoch": best_epoch, "params": n_params,
                       "config": vars(args), "history": history}, f, indent=2)
        print(f"\nDONE. Best val_acc={best_acc:.4f} macro_f1={best_f1:.4f} "
              f"at epoch {best_epoch}.")
    else:
        print(f"\nSMOKE TEST OK ({args.max_batches} batches/epoch). "
              f"No checkpoint written.")


if __name__ == "__main__":
    main()
