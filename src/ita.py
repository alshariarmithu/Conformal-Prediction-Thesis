import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FITZ_TO_GROUP, GROUP_TO_IDX, GROUPS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

KINYANJUI = [(55, 1), (41, 2), (28, 3), (19, 4), (10, 5)]   # ITA > t -> type; else VI
PATCH_FRAC = 0.08                                             # patch side / image side
# patch centres as fractions of the square side: edge midpoints + inset corners
PATCH_CENTRES = [(0.94, 0.50), (0.06, 0.50), (0.50, 0.06), (0.50, 0.94),
                 (0.88, 0.88), (0.88, 0.12), (0.12, 0.12), (0.12, 0.88)]


def ita_from_lab(L, b):
    return np.degrees(np.arctan2(L - 50.0, b))


def ita_to_fitz(ita):
    if not np.isfinite(ita):
        return -1
    for t, ftype in KINYANJUI:
        if ita > t:
            return ftype
    return 6


def to_lab(rgb_uint8):
    """float CIELAB: L in [0, 100], a/b roughly [-128, 127]."""
    return cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def center_square(img):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def ita_patch(rgb):
    sq = center_square(rgb)
    lab = to_lab(sq)
    s = sq.shape[0]
    half = max(2, int(PATCH_FRAC * s) // 2)
    itas = []
    for fy, fx in PATCH_CENTRES:
        cy, cx = int(fy * s), int(fx * s)
        p = lab[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
        itas.append(ita_from_lab(p[..., 0].mean(), p[..., 2].mean()))
    return float(np.max(itas))


def skin_mask(rgb, lab):
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    m = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    L = lab[..., 0]
    m &= (L > 15) & (L < 95)                 # drop deep shadow and specular highlights
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def ita_skin(rgb):
    lab = to_lab(rgb)
    m = skin_mask(rgb, lab)
    frac = m.mean()
    if frac < 0.02:
        return ita_patch(rgb), float(frac)
    ita = ita_from_lab(lab[..., 0][m], lab[..., 2][m])
    return float(np.median(ita)), float(frac)


def process(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        return path.stem, np.nan, np.nan, np.nan
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    s, frac = ita_skin(rgb)
    return path.stem, ita_patch(rgb), s, frac


# ----------------------------------------------------------------------------
def group_from_ita(ita, cuts):
    """Group index from decreasing ITA cut-points: ITA > cuts[0] -> 0 (lightest),
    cuts[1] < ITA <= cuts[0] -> 1, ..., ITA <= cuts[-1] -> last group (darkest)."""
    return (np.asarray(ita, dtype=float)[:, None] <= np.asarray(cuts)).sum(axis=1)


def tuned_cutpoints(ita, true_group, n_groups):
    """The n_groups - 1 whole-degree cut-points with the best balanced accuracy vs true
    groups. Built one group at a time (dynamic programming), so the optimum is exact."""
    ita, true_group = np.asarray(ita), np.asarray(true_group)
    grid = np.arange(79, -31, -1.0)                                 # high ITA (light) to low
    # above[g, i] = share of group g with ITA > grid[i]
    above = np.array([(ita[true_group == g][:, None] > grid).mean(axis=0)
                      for g in range(n_groups)])
    best, back = above[0], []                                       # group 0 lies above cut i
    for g in range(1, n_groups - 1):                                # group g: cut j down to cut i
        gain = np.where(np.arange(len(grid))[:, None] < np.arange(len(grid)),
                        best[:, None] + above[g][None, :] - above[g][:, None], -np.inf)
        back.append(gain.argmax(axis=0))
        best = gain.max(axis=0)
    total = best + 1 - above[-1]                                    # last group: at or below cut i
    idx = [int(total.argmax())]
    for b in reversed(back):
        idx.append(int(b[idx[-1]]))
    return [float(grid[i]) for i in reversed(idx)], float(total.max() / n_groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=ROOT / "data/processed")
    ap.add_argument("--splits-dir", default=ROOT / "data/splits")
    ap.add_argument("--out", default=ROOT / "results/tables/ita_estimates.csv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    splits = []
    for name in ("train", "val", "cal", "test"):
        s = pd.read_csv(Path(args.splits_dir) / f"{name}.csv")
        s["split"] = name
        splits.append(s)
    df = pd.concat(splits, ignore_index=True)

    paths = [Path(args.img_dir) / f"{h}.jpg" for h in df["md5hash"]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(process, paths, chunksize=32))
    est = pd.DataFrame(res, columns=["md5hash", "ita_patch", "ita_skin", "skin_frac"])
    df = df.merge(est, on="md5hash", how="left")

    for m in ("patch", "skin"):
        df[f"fitz_ita_{m}"] = df[f"ita_{m}"].map(ita_to_fitz)
        df[f"group_ita_{m}"] = df[f"fitz_ita_{m}"].map(FITZ_TO_GROUP).map(GROUP_TO_IDX)
        tr = df["split"] == "train"
        cuts, bacc = tuned_cutpoints(df.loc[tr, f"ita_{m}"], df.loc[tr, "group_idx"], len(GROUPS))
        df[f"group_ita_{m}_tuned"] = group_from_ita(df[f"ita_{m}"], cuts)
        print(f"{m}: tuned cut-points on train between types {'|'.join(GROUPS)}: {cuts} "
              f"(train balanced acc {bacc:.3f})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows -> {out}")
    print(f"skin-mask fallback to patch: {(df['skin_frac'] < 0.02).mean():.1%} of images")
    for col in ("group_ita_patch", "group_ita_skin", "group_ita_patch_tuned", "group_ita_skin_tuned"):
        acc = (df[col] == df["group_idx"]).mean()
        print(f"{col:24s} agreement with true group: {acc:.3f}")


if __name__ == "__main__":
    main()
