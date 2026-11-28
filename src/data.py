"""Fitzpatrick17k metadata, skin-type grouping, stratified splits and Dataset.

CLI (run after images are downloaded/resized):
    python src/data.py --img-dir data/processed

Creates data/splits/{train,val,cal,test}.csv and results/tables/dataset_stats.csv.
Split: train 60% (of which 10% is held out as `val` for checkpoint selection),
calibration 20%, test 20%, stratified by skin group x label, seed 42.
`val` is carved from the training portion so cal/test never influence training.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

LABELS = ["non-neoplastic", "benign", "malignant"]          # 3-class partition
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}
GROUPS = ["G1", "G2", "G3"]                                    # lighter / medium / darker
FITZ_TO_GROUP = {1: "G1", 2: "G1", 3: "G2", 4: "G2", 5: "G3", 6: "G3"}
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUPS)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Metadata and splits
# ----------------------------------------------------------------------------
def load_metadata(csv_path, img_dir=None) -> pd.DataFrame:
    """Load CSV, drop unknown skin type, add group / label indices.

    If img_dir is given, keep only rows whose image `<md5hash>.jpg` exists.
    """
    df = pd.read_csv(csv_path)
    n_all = len(df)
    df = df[df["fitzpatrick_scale"].isin(FITZ_TO_GROUP)].copy()
    n_known = len(df)
    df["fitz"] = df["fitzpatrick_scale"].astype(int)
    df["group"] = df["fitz"].map(FITZ_TO_GROUP)
    df["group_idx"] = df["group"].map(GROUP_TO_IDX)
    df["label"] = df["three_partition_label"]
    df["y"] = df["label"].map(LABEL_TO_IDX)
    df = df.drop_duplicates("md5hash")
    if img_dir is not None:
        img_dir = Path(img_dir)
        available = {p.stem for p in img_dir.glob("*.jpg")}
        df = df[df["md5hash"].isin(available)]
    print(f"CSV rows: {n_all} | known skin type: {n_known} | usable images: {len(df)}")
    return df[["md5hash", "y", "label", "fitz", "group", "group_idx"]].reset_index(drop=True)


def make_splits(df: pd.DataFrame, seed: int = 42, val_frac_of_train: float = 0.1):
    strat = df["group"] + "_" + df["label"]
    train, rest = train_test_split(df, test_size=0.4, stratify=strat, random_state=seed)
    cal, test = train_test_split(rest, test_size=0.5,
                                 stratify=rest["group"] + "_" + rest["label"],
                                 random_state=seed)
    train, val = train_test_split(train, test_size=val_frac_of_train,
                                  stratify=train["group"] + "_" + train["label"],
                                  random_state=seed)
    return {"train": train, "val": val, "cal": cal, "test": test}


def split_stats(splits: dict) -> pd.DataFrame:
    rows = []
    for name, s in splits.items():
        tab = s.groupby(["group", "label"]).size().unstack(fill_value=0)
        tab = tab.reindex(index=GROUPS, columns=LABELS, fill_value=0)
        tab["total"] = tab.sum(axis=1)
        tab.insert(0, "split", name)
        rows.append(tab.reset_index())
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# PyTorch dataset
# ----------------------------------------------------------------------------
def get_transforms(train: bool, crop: int = 224):
    from torchvision import transforms as T
    if train:
        return T.Compose([
            T.RandomResizedCrop(crop, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            # light jitter only, so skin tone is not altered heavily
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.0),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(crop),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SkinDataset:
    """Returns (image_tensor, y, group_idx, index)."""

    def __init__(self, df: pd.DataFrame, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        from PIL import Image
        r = self.df.iloc[i]
        img = Image.open(self.img_dir / f"{r.md5hash}.jpg").convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(r.y), int(r.group_idx), i


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=ROOT / "data/raw/fitzpatrick17k.csv")
    ap.add_argument("--img-dir", default=ROOT / "data/processed")
    ap.add_argument("--out-dir", default=ROOT / "data/splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_metadata(args.csv, args.img_dir)
    splits = make_splits(df, seed=args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        s.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(s)}")

    stats = split_stats(splits)
    tables = ROOT / "results/tables"
    tables.mkdir(parents=True, exist_ok=True)
    stats.to_csv(tables / "dataset_stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
