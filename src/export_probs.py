"""Save softmax outputs for calibration and test images to .npz.

Run on Kaggle right after training (same session, GPU), e.g.
    python src/export_probs.py --ckpt /kaggle/working/run/best.pt \
        --img-dir /kaggle/input/<name>/processed --splits-dir /kaggle/input/<name>/splits \
        --out /kaggle/working/resnet50_seed42.npz

Local default:
    python src/export_probs.py --ckpt checkpoints/resnet50_seed42/best.pt

The .npz contains, aligned row by row:
    md5hash (str), split ("cal"/"test"), y, fitz, group_idx, probs (n, K), logits (n, K)
plus `labels` and `groups` (name arrays). It also writes a per-group accuracy
table next to the output (accuracy_<stem>.csv).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import GROUPS, LABELS, SkinDataset, get_transforms  # noqa: E402
from train import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def predict(model, df, img_dir, device, batch_size, workers):
    ds = SkinDataset(df, img_dir, get_transforms(train=False))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda")
    model.eval()
    out = []
    for x, _, _, _ in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=ROOT / "checkpoints/resnet50_seed42/best.pt")
    ap.add_argument("--img-dir", default=ROOT / "data/processed")
    ap.add_argument("--splits-dir", default=ROOT / "data/splits")
    ap.add_argument("--out", default=ROOT / "results/probs/resnet50_seed42.npz")
    ap.add_argument("--splits", nargs="+", default=["cal", "test"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(len(LABELS), pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    print(f"loaded {args.ckpt} (epoch {ck.get('epoch')}, val_acc {ck.get('val_acc')})")

    frames = []
    for name in args.splits:
        df = pd.read_csv(Path(args.splits_dir) / f"{name}.csv")
        df["split"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    logits = predict(model, df, args.img_dir, device, args.batch_size, args.workers)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        md5hash=df["md5hash"].to_numpy(str), split=df["split"].to_numpy(str),
        y=df["y"].to_numpy(int), fitz=df["fitz"].to_numpy(int),
        group_idx=df["group_idx"].to_numpy(int),
        probs=probs.astype(np.float32), logits=logits.astype(np.float32),
        labels=np.array(LABELS), groups=np.array(GROUPS),
    )
    print(f"saved {len(df)} rows -> {out}")

    # accuracy per split x group (motivation table)
    df["correct"] = probs.argmax(1) == df["y"].to_numpy()
    rows = []
    for split, s in [("cal+test", df)] + list(df.groupby("split")):
        row = {"split": split, "n": len(s), "acc_all": s["correct"].mean()}
        for g in GROUPS:
            m = s["group"] == g
            row[f"acc_{g}"], row[f"n_{g}"] = s.loc[m, "correct"].mean(), int(m.sum())
        rows.append(row)
    acc = pd.DataFrame(rows)
    acc_path = out.with_name(f"accuracy_{out.stem}.csv")
    acc.to_csv(acc_path, index=False)
    print(acc.to_string(index=False))


if __name__ == "__main__":
    main()
