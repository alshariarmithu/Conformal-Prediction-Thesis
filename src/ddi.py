import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import LABEL_TO_IDX, LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DDI_DIR = ROOT / "data/raw/DDI"

# DDI only records skin tone as I-II / III-IV / V-VI, so it keeps 3 groups of its own
GROUPS = ["G1", "G2", "G3"]
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUPS)}
TONE_TO_GROUP = {12: "G1", 34: "G2", 56: "G3"}
BIN_LABELS = ["not-malignant", "malignant"]                 # binary label order on DDI
MALIGNANT_IDX = LABEL_TO_IDX["malignant"]                   # column of p_malignant in 3-class probs


# ----------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------
def _to_bool(s: pd.Series) -> pd.Series:
    """`malignant` is read as bool normally, but accept 'True'/'False'/1/0 strings too."""
    if s.dtype == bool:
        return s
    m = s.astype(str).str.strip().str.lower().map({"true": True, "false": False,
                                                    "1": True, "0": False})
    if m.isna().any():
        raise ValueError(f"unexpected values in 'malignant': {sorted(s[m.isna()].unique())}")
    return m.astype(bool)


def load_ddi_metadata(csv_path=DDI_DIR / "ddi_metadata.csv", img_dir=DDI_DIR,
                      check_images=True) -> pd.DataFrame:
    """Load DDI metadata and add group / label columns in the same encoding as data.py.

    Returns columns: file, ddi_id, skin_tone, group, group_idx, malignant, y, disease
      y = 1 if malignant else 0 (binary, BIN_LABELS order).
    Rows whose image is missing are dropped (with a message) when check_images=True.
    """
    df = pd.read_csv(csv_path, index_col=0)
    need = {"DDI_ID", "DDI_file", "skin_tone", "malignant", "disease"}
    missing_cols = need - set(df.columns)
    if missing_cols:
        raise ValueError(f"{csv_path} is missing columns {sorted(missing_cols)}")

    df = df.rename(columns={"DDI_ID": "ddi_id", "DDI_file": "file"})
    # match on the file NAME only, so Windows and Linux paths both work
    df["file"] = df["file"].map(lambda f: Path(str(f)).name)
    df["skin_tone"] = df["skin_tone"].astype(int)
    bad = ~df["skin_tone"].isin(TONE_TO_GROUP)
    if bad.any():
        raise ValueError(f"unexpected skin_tone values: {sorted(df.loc[bad, 'skin_tone'].unique())}")
    df["group"] = df["skin_tone"].map(TONE_TO_GROUP)
    df["group_idx"] = df["group"].map(GROUP_TO_IDX)
    df["malignant"] = _to_bool(df["malignant"])
    df["y"] = df["malignant"].astype(int)

    if df["file"].duplicated().any():
        raise ValueError("duplicate DDI_file entries in metadata")

    n_csv = len(df)
    if check_images:
        img_dir = Path(img_dir)
        exists = df["file"].map(lambda f: (img_dir / f).is_file())
        if not exists.all():
            print(f"WARNING: {int((~exists).sum())} images listed in the CSV are missing; dropped.")
        df = df[exists]
    print(f"DDI rows in CSV: {n_csv} | usable images: {len(df)}")
    cols = ["file", "ddi_id", "skin_tone", "group", "group_idx", "malignant", "y", "disease"]
    return df[cols].reset_index(drop=True)


def ddi_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Group x (benign, malignant) counts, plus total and malignant share."""
    tab = (df.assign(label=np.where(df["malignant"], "malignant", "benign"))
             .groupby(["group", "label"]).size().unstack(fill_value=0)
             .reindex(index=GROUPS, columns=["benign", "malignant"], fill_value=0))
    tab["total"] = tab.sum(axis=1)
    tab["malignant_share"] = (tab["malignant"] / tab["total"]).round(3)
    return tab.reset_index()


def _norm_name(s: str) -> str:
    return " ".join(str(s).lower().replace("-", " ").replace("_", " ").split())


def map_to_fitz_three_class(df: pd.DataFrame,
                            fitz_csv=ROOT / "data/raw/fitzpatrick17k.csv") -> pd.DataFrame:
    """Add `fitz_three_class`: the Fitzpatrick17k 3-class label of the same disease name
    (NaN when the disease does not occur in Fitzpatrick17k). Exact match after lower-casing
    and turning '-' / '_' into spaces; it does not guess synonyms."""
    fz = pd.read_csv(fitz_csv, usecols=["label", "three_partition_label"])
    fz["key"] = fz["label"].map(_norm_name)
    lut = fz.groupby("key")["three_partition_label"].agg(lambda s: s.mode().iat[0])
    out = df.copy()
    out["fitz_three_class"] = out["disease"].map(_norm_name).map(lut)
    return out


# ----------------------------------------------------------------------------
# Model output on DDI
# ----------------------------------------------------------------------------
def to_binary_probs(probs3: np.ndarray) -> np.ndarray:
    """(n, 3) probs in LABELS order -> (n, 2) [p_not_malignant, p_malignant].

    Conformal scores (APS/RAPS) can then be computed on DDI's binary labels with
    conformal.score_matrix exactly as for the 3-class case.
    """
    probs3 = np.asarray(probs3, dtype=np.float64)
    if probs3.ndim != 2 or probs3.shape[1] != len(LABELS):
        raise ValueError(f"expected (n, {len(LABELS)}) probs, got {probs3.shape}")
    p_mal = probs3[:, MALIGNANT_IDX]
    return np.stack([1.0 - p_mal, p_mal], axis=1)


# ----------------------------------------------------------------------------
# PyTorch dataset
# ----------------------------------------------------------------------------
class DDIDataset:
    """Returns (image_tensor, y, group_idx, index), the same as data.SkinDataset.

    y is binary (0 benign, 1 malignant). Use data.get_transforms(train=False):
    Resize(256) handles DDI's raw PNG sizes, so no separate resize step is needed.
    """

    def __init__(self, df: pd.DataFrame, img_dir=DDI_DIR, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        from PIL import Image
        r = self.df.iloc[i]
        img = Image.open(self.img_dir / r.file).convert("RGB")     # PNGs may carry alpha
        if self.transform is not None:
            img = self.transform(img)
        return img, int(r.y), int(r.group_idx), i


def export_probs(ckpt, out, img_dir=DDI_DIR, batch_size=64, workers=2):
    """Run a trained 3-class checkpoint on all of DDI and save softmax to .npz.

    Keys (row-aligned): file, ddi_id, y (binary), skin_tone, group_idx, disease,
    probs (n, 3), logits (n, 3), labels, groups, bin_labels.
    """
    import torch
    from torch.utils.data import DataLoader
    from data import get_transforms
    from train import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(len(LABELS), pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {ckpt} (epoch {ck.get('epoch')}, val_acc {ck.get('val_acc')})")

    df = load_ddi_metadata(Path(img_dir) / "ddi_metadata.csv", img_dir)
    dl = DataLoader(DDIDataset(df, img_dir, get_transforms(train=False)),
                    batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda")
    chunks = []
    with torch.no_grad():
        for x, _, _, _ in dl:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                chunks.append(model(x.to(device)).float().cpu())
    logits = torch.cat(chunks).numpy()
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        file=df["file"].to_numpy(str), ddi_id=df["ddi_id"].to_numpy(int),
        y=df["y"].to_numpy(int), skin_tone=df["skin_tone"].to_numpy(int),
        group_idx=df["group_idx"].to_numpy(int), disease=df["disease"].to_numpy(str),
        probs=probs.astype(np.float32), logits=logits.astype(np.float32),
        labels=np.array(LABELS), groups=np.array(GROUPS), bin_labels=np.array(BIN_LABELS),
    )
    print(f"saved {len(df)} rows -> {out}")

    # binary accuracy per group (argmax of the collapsed probabilities)
    pred = to_binary_probs(probs).argmax(1)
    df["correct"] = pred == df["y"].to_numpy()
    acc = df.groupby("group")["correct"].agg(["mean", "size"]).reindex(GROUPS)
    print(f"binary accuracy overall {df['correct'].mean():.3f}")
    print(acc.rename(columns={"mean": "acc", "size": "n"}).to_string())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=DDI_DIR)
    ap.add_argument("--map-fitz", action="store_true",
                    help="map DDI diseases to Fitzpatrick17k 3-class labels and save a table")
    ap.add_argument("--ckpt", default=None, help="if given, export softmax on DDI")
    ap.add_argument("--out", default=ROOT / "results/probs/ddi_resnet50_seed42.npz")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    if args.ckpt:
        export_probs(args.ckpt, args.out, args.img_dir, args.batch_size, args.workers)
        return

    df = load_ddi_metadata(Path(args.img_dir) / "ddi_metadata.csv", args.img_dir)
    print(ddi_stats(df).to_string(index=False))
    print(f"distinct diseases: {df['disease'].nunique()}")

    if args.map_fitz:
        m = map_to_fitz_three_class(df)
        per_disease = (m.groupby(["disease", "malignant"], dropna=False)
                         .agg(n=("file", "size"), fitz_three_class=("fitz_three_class", "first"))
                         .reset_index().sort_values("n", ascending=False))
        out = ROOT / "results/tables/ddi_disease_map.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        per_disease.to_csv(out, index=False)
        matched = m["fitz_three_class"].notna()
        print(f"\nimages whose disease is in Fitzpatrick17k: {int(matched.sum())} / {len(m)}")
        print(m.loc[matched].groupby(["fitz_three_class", "malignant"]).size().to_string())
        print(f"per-disease table -> {out}")


if __name__ == "__main__":
    main()
