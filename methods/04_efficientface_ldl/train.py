"""
Train Method 4 — EfficientFace-style lightweight student + Label Distribution
Learning (LDL) via a label-distribution-generator (LDG) teacher.

This is the training recipe from the EfficientFace paper (AAAI'21):
  * Stage 1 — train a teacher ("LDG") on the HARD single labels.
  * Stage 2 — the teacher's softmax is a soft *label distribution*; train the
    lightweight student against that distribution (LDL cross-entropy), blended
    with a small hard-label term. Only the student is used at inference.

The whole method trains from scratch (no ImageNet download), so there is NO
pretrained freeze/unfreeze transition (the failure mode of Method 3). Stability
features: gradient clipping every step, NaN/inf guard, epoch-loss spike guard
that aborts with a clear error, warmup+cosine LR (smooth, no abrupt jump), and
raw loss logged every epoch (and per batch in smoke mode).

Examples
--------
  python methods/04_efficientface_ldl/train.py                 # full recipe
  python methods/04_efficientface_ldl/train.py --max-batches 4  # smoke test

Outputs: checkpoints/teacher.pt, checkpoints/best.pt (student), results.json.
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
                     class_weights, compute_mean_std, load_train, make_split,
                     normalize, select_device, set_all_seeds)
from model import build_student, build_teacher

CKPT_DIR = HERE / "checkpoints"


# ---------------------------------------------------------------------------
# Stability helpers
# ---------------------------------------------------------------------------
class TrainingInstabilityError(RuntimeError):
    pass


def check_finite(loss: torch.Tensor, batch: int, stage: str) -> None:
    if not torch.isfinite(loss):
        raise TrainingInstabilityError(
            f"[{stage}] non-finite loss (NaN/inf) at batch {batch}. "
            f"Aborting — lower the LR and/or check the data.")


def check_epoch_spike(prev: float, cur: float, stage: str, factor: float = 10.0):
    if math.isfinite(prev) and math.isfinite(cur) and cur > prev * factor and cur > 2.0:
        raise TrainingInstabilityError(
            f"[{stage}] loss spiked {prev:.3f} -> {cur:.3f} (>{factor}x) "
            f"between epochs. Aborting instead of training on a diverged model.")


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    """Smooth LR: linear warmup then cosine decay (never jumps abruptly)."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, p)))


def set_lr(optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


# ---------------------------------------------------------------------------
# Epoch
# ---------------------------------------------------------------------------
def run_epoch(model, loader, device, mean, std, train: bool, optimizer=None,
              step=(0, 0), base_lr=1e-3, warmup=100, clip=1.0,
              teacher=None, ldl_w=0.0, max_batches=0, stage="stage"):
    model.train() if train else model.eval()
    if teacher is not None:
        teacher.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    global_step, total_steps = step

    with torch.enable_grad() if train else torch.no_grad():
        for bi, (xb, yb) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            xb = xb.to(device)
            yb = yb.to(device)
            if train:
                xb = augment_batch(xb)
                lr = cosine_lr(global_step, total_steps, base_lr, warmup)
                set_lr(optimizer, lr)
                optimizer.zero_grad()
            xn = normalize(xb, mean, std)
            logits = model(xn)

            # hard-label term (class-weighted CE + mild label smoothing)
            loss_hard = F.cross_entropy(logits, yb, weight=CLASS_W,
                                        label_smoothing=0.05)
            loss_ldl = torch.zeros((), device=device)
            if teacher is not None:
                with torch.no_grad():
                    t_prob = F.softmax(teacher(xn), dim=1)   # soft label distribution
                logp = F.log_softmax(logits, dim=1)
                loss_ldl = -(t_prob * logp).sum(dim=1).mean()  # CE-to-distribution (KL)
                loss = (1.0 - ldl_w) * loss_hard + ldl_w * loss_ldl
            else:
                loss = loss_hard

            if train:
                check_finite(loss, bi, stage)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)  # always clip
                optimizer.step()
                global_step += 1

            total_loss += loss.item() * xb.size(0)
            n += xb.size(0)
            preds.append(logits.argmax(1).detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())
            if train and bi < 6:
                print(f"    [{stage}] batch {bi:2d} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} "
                      f"loss={loss.item():.4f} hard={loss_hard.item():.4f} "
                      f"ldl={float(loss_ldl.detach()):.4f}", flush=True)

    pred, true = np.concatenate(preds), np.concatenate(trues)
    acc = float(accuracy_score(true, pred))
    f1 = float(f1_score(true, pred, labels=range(len(CLASSES)),
                        average="macro", zero_division=0))
    return total_loss / n, acc, f1, global_step


CLASS_W: torch.Tensor = None  # set in main()


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------
def train_phase(model, train_loader, val_loader, device, mean, std, epochs,
                base_lr, clip, teacher, ldl_w, max_batches, tag, stage,
                warmup_epochs=1):
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=5e-4)
    total_steps = epochs * len(train_loader)
    warmup = warmup_epochs * len(train_loader)
    gstep = 0
    best_acc, best_f1, best_epoch = -1.0, -1.0, -1
    history = []
    prev_loss = float("inf")

    for ep in range(1, epochs + 1):
        te = time.time()
        tr_loss, tr_acc, tr_f1, gstep = run_epoch(
            model, train_loader, device, mean, std, True, opt,
            step=(gstep, total_steps), base_lr=base_lr, warmup=warmup,
            clip=clip, teacher=teacher, ldl_w=ldl_w,
            max_batches=max_batches, stage=stage)
        check_epoch_spike(prev_loss, tr_loss, stage)
        prev_loss = tr_loss
        va_loss, va_acc, va_f1, _ = run_epoch(
            model, val_loader, device, mean, std, False,
            max_batches=max_batches, stage=stage)
        print(f"[{stage}] epoch {ep:2d}/{epochs} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | "
              f"{time.time()-te:.1f}s", flush=True)
        history.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_acc > best_acc and not max_batches:
            best_acc, best_f1, best_epoch = va_acc, va_f1, ep
            torch.save({"model_state": model.state_dict(), "stage": stage,
                        "val_acc": va_acc, "val_f1": va_f1, "classes": CLASSES,
                        "mean": mean, "std": std}, CKPT_DIR / f"{tag}.pt")
            print(f"  -> saved best {stage} (val_acc {va_acc:.4f})", flush=True)

    return best_acc, best_f1, best_epoch, history


def main():
    global CLASS_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-epochs", type=int, default=25)
    ap.add_argument("--student-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--teacher-lr", type=float, default=1e-3)
    ap.add_argument("--student-lr", type=float, default=1e-3)
    ap.add_argument("--ldl-weight", type=float, default=0.6,
                    help="weight on LDL (teacher soft) term; 0.6 soft + 0.4 hard")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-batches", type=int, default=0,
                    help="smoke test: cap batches per epoch (0 = full)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    print(f"Device: {device} | method: EfficientFace + LDL (trained from scratch)")

    print("Loading training images ...")
    images, labels, _ = load_train()
    mean, std = compute_mean_std(images)
    print(f"  {len(images)} images | normalisation mean={mean:.4f} std={std:.4f} "
          f"(dataset-computed grayscale stats)")

    split_path = HERE / "split_indices.npz"
    train_idx, val_idx = make_split(labels, seed=args.seed, cache_path=split_path)
    print(f"  split: {len(train_idx)} train / {len(val_idx)} val")

    CLASS_W = torch.tensor(class_weights(labels), device=device)

    pin = device.type == "cuda"
    train_loader = DataLoader(FERTensorDataset(images, labels, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(FERTensorDataset(images, labels, val_idx),
                            batch_size=512, shuffle=False, num_workers=0,
                            pin_memory=pin)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    mb = args.max_batches
    t_epochs = max(1, args.teacher_epochs) if not mb else 1
    s_epochs = max(1, args.student_epochs) if not mb else 1

    # ---------------- Stage 1: teacher (LDG) on hard labels ----------------
    print("\n=== Stage 1: train LDG teacher (hard labels) ===")
    teacher = build_teacher().to(device)
    print(f"teacher params: {sum(p.numel() for p in teacher.parameters())/1e6:.2f}M")
    print("  (per-batch training losses for the first few batches are logged to "
          "verify stability)")
    t_best, t_f1, t_ep, t_hist = train_phase(
        teacher, train_loader, val_loader, device, mean, std, t_epochs,
        base_lr=args.teacher_lr, clip=args.clip, teacher=None, ldl_w=0.0,
        max_batches=mb, tag="teacher", stage="teacher")
    print(f"Stage1 best teacher val_acc={t_best:.4f} f1={t_f1:.4f} (ep {t_ep})")

    # ---------------- Stage 2: student LDL (teacher soft + hard) -----------
    print("\n=== Stage 2: train lightweight student with LDL ===")
    student = build_student().to(device)
    print(f"student params: {sum(p.numel() for p in student.parameters())/1e6:.2f}M")
    s_best, s_f1, s_ep, s_hist = train_phase(
        student, train_loader, val_loader, device, mean, std, s_epochs,
        base_lr=args.student_lr, clip=args.clip, teacher=teacher,
        ldl_w=args.ldl_weight, max_batches=mb, tag="best", stage="student")
    print(f"Stage2 best student val_acc={s_best:.4f} f1={s_f1:.4f} (ep {s_ep})")

    if not mb:
        with open(HERE / "results.json", "w") as f:
            json.dump({"teacher_best_val_acc": t_best, "teacher_best_f1": t_f1,
                       "student_best_val_acc": s_best, "student_best_macro_f1": s_f1,
                       "student_best_epoch": s_ep, "config": vars(args),
                       "teacher_history": t_hist, "student_history": s_hist},
                      f, indent=2)
        print(f"\nDONE. Student val_acc={s_best:.4f} macro_f1={s_f1:.4f}. "
              f"-> checkpoints/best.pt, results.json")
    else:
        print(f"\nSMOKE TEST OK ({mb} batches/stage). No checkpoint/results written.")


if __name__ == "__main__":
    main()
