"""Train a ResNet-50 classifier on Fitzpatrick17k (3-class partition).

Designed for Kaggle GPU, but runs on CPU for a quick smoke test:
    python src/train.py --subset 200 --epochs 1 --workers 0

On Kaggle (dataset mounted read-only under /kaggle/input/<name>):
    python src/train.py --img-dir /kaggle/input/<name>/processed \
        --splits-dir /kaggle/input/<name>/splits --out-dir /kaggle/working/run

Checkpoints: <out-dir>/last.pt (every epoch, used for --resume) and
<out-dir>/best.pt (best validation accuracy). History: <out-dir>/history.csv.
Model selection uses the `val` split (carved from train), never cal/test.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import GROUPS, LABELS, SkinDataset, get_transforms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=ROOT / "data/processed")
    ap.add_argument("--splits-dir", default=ROOT / "data/splits")
    ap.add_argument("--out-dir", default=ROOT / "checkpoints/resnet50_seed42")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0,
                    help="if >0, use only N train images (and N//4 val) for a smoke test")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_model(num_classes, pretrained=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    ys, gs, preds = [], [], []
    for x, y, g, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        preds.append(logits.argmax(1).cpu())
        ys.append(y)
        gs.append(g)
    y, g, p = torch.cat(ys), torch.cat(gs), torch.cat(preds)
    out = {"acc": (p == y).float().mean().item()}
    for gi, gname in enumerate(GROUPS):
        mask = g == gi
        out[f"acc_{gname}"] = (p[mask] == y[mask]).float().mean().item() if mask.any() else float("nan")
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} amp={use_amp}")

    splits = Path(args.splits_dir)
    train_df = pd.read_csv(splits / "train.csv")
    val_df = pd.read_csv(splits / "val.csv")
    if args.subset > 0:
        train_df = train_df.sample(min(args.subset, len(train_df)), random_state=args.seed)
        val_df = val_df.sample(min(max(args.subset // 4, 8), len(val_df)), random_state=args.seed)
    print(f"train={len(train_df)} val={len(val_df)}")

    train_ds = SkinDataset(train_df, args.img_dir, get_transforms(train=True))
    val_ds = SkinDataset(val_df, args.img_dir, get_transforms(train=False))
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=pin, drop_last=False,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.workers, pin_memory=pin,
                        persistent_workers=args.workers > 0)

    model = build_model(len(LABELS), pretrained=not args.no_pretrained).to(device)

    weight = None
    if not args.no_class_weights:
        counts = np.bincount(train_df["y"], minlength=len(LABELS)).astype(float)
        w = counts.sum() / (len(LABELS) * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print("class weights:", np.round(w, 3).tolist())
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch, best_acc = 0, -1.0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
        print(f"resumed from epoch {start_epoch}, best_acc={best_acc:.4f}")

    hist_path = out_dir / "history.csv"
    fields = ["epoch", "train_loss", "train_acc", "val_acc"] + [f"val_acc_{g}" for g in GROUPS] + ["lr", "sec"]
    if not (args.resume and hist_path.exists()):
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, loss_sum, correct, n = time.time(), 0.0, 0, 0
        for x, y, _, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        scheduler.step()

        val = evaluate(model, val_dl, device, use_amp)
        sec = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        row = [epoch, loss_sum / n, correct / n, val["acc"]] + [val[f"acc_{g}"] for g in GROUPS] + [lr, sec]
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch + 1}/{args.epochs} loss={loss_sum / n:.4f} train_acc={correct / n:.3f} "
              f"val_acc={val['acc']:.3f} " + " ".join(f"{g}={val[f'acc_{g}']:.3f}" for g in GROUPS)
              + f" ({sec:.0f}s)", flush=True)

        is_best = val["acc"] > best_acc
        best_acc = max(best_acc, val["acc"])
        ck = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch, "best_acc": best_acc, "args": vars(args)}
        torch.save(ck, last_path)
        if is_best:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_acc": val["acc"],
                        "labels": LABELS, "args": vars(args)}, best_path)

    print(f"Done. best val_acc={best_acc:.4f}; checkpoint: {best_path}")


if __name__ == "__main__":
    main()
