"""Qualitative examples for the report (Section 4.5.2).

    python src/qualitative.py

1. Prediction sets of real test images under Marginal vs Mondrian CP
   (APS, alpha = 0.1, split 0 of the experiments protocol, true groups).
   -> results/figures/qual_sets.{png,pdf}, results/tables/qual_sets.csv
2. Where the literature patch-ITA method samples "skin": darker-skin images
   (true type V-VI) that patch-ITA assigns to G1, with the 8 patches drawn.
   -> results/figures/qual_ita_patches.{png,pdf}, results/tables/qual_ita_patches.csv
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformal import (calibrate_marginal, calibrate_mondrian, predict_sets,  # noqa: E402
                       score_matrix, true_label_scores)
from experiments import load_config, load_probs, resplit  # noqa: E402
from ita import PATCH_CENTRES, PATCH_FRAC, center_square  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "results/figures", ROOT / "results/tables"
IMG = ROOT / "data/processed"
SHORT = {"non-neoplastic": "non-neo.", "benign": "benign", "malignant": "malignant"}
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}


def load_rgb(h):
    bgr = cv2.imread(str(IMG / f"{h}.jpg"))
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fmt_set(row, labels):
    return "{" + ", ".join(SHORT[labels[k]] for k in np.flatnonzero(row)) + "}"


def aps_sets(cfg, d, s):
    """Marginal and Mondrian APS sets on split s (same protocol and draws as experiments.py)."""
    alpha, seed, k = cfg["conformal"]["alpha"], cfg["seed"], len(d["groups"])
    g, y, p = d["group_idx"], d["y"], d["probs"]
    cal, test = resplit(g, seed + s)
    rng = np.random.default_rng(10_000 + seed + s)
    u_cal, u_test = rng.uniform(size=len(cal)), rng.uniform(size=len(test))
    s_cal = true_label_scores(score_matrix(p[cal], "aps", u_cal), y[cal])
    q_marg = calibrate_marginal(s_cal, alpha)
    q_mond = calibrate_mondrian(s_cal, g[cal], alpha, k)
    s_test = score_matrix(p[test], "aps", u_test)
    return test, predict_sets(s_test, q_marg), predict_sets(s_test, q_mond[g[test]]), q_marg, q_mond


def prediction_set_examples(cfg, d, max_splits=20):
    labels = [str(x) for x in d["labels"]]
    g, y, p = d["group_idx"], d["y"], d["probs"]
    titles = ["Marginal misses, Mondrian covers (G1, malignant)",
              "Marginal misses, Mondrian covers (G1)",
              "Both cover with one label (G3)",
              "Both miss (G2)"]
    found = {}
    for s in range(max_splits):
        test, marg, mond, q_marg, q_mond = aps_sets(cfg, d, s)
        if s == 0:
            print(f"split 0 APS thresholds: marginal {q_marg:.3f}; Mondrian "
                  + ", ".join(f"G{i + 1} {q:.3f}" for i, q in enumerate(q_mond)))
        yt, gt = y[test], g[test]
        hit_m, hit_o = marg[np.arange(len(test)), yt], mond[np.arange(len(test)), yt]
        # empty sets (possible with randomized APS) are excluded to keep examples readable
        nonempty = (marg.sum(1) > 0) & (mond.sum(1) > 0)
        masks = [nonempty & (gt == 0) & ~hit_m & hit_o & (yt == 2),
                 nonempty & (gt == 0) & ~hit_m & hit_o & (yt != 2),
                 nonempty & (gt == 2) & hit_m & hit_o & (marg.sum(1) == 1) & (mond.sum(1) == 1),
                 nonempty & (gt == 1) & ~hit_m & ~hit_o]
        for title, mask in zip(titles, masks):
            idx = np.flatnonzero(mask)
            if title in found or len(idx) == 0:
                continue
            j = idx[np.argmax(p[test[idx], yt[idx]])]     # deterministic pick
            i = test[j]
            found[title] = dict(case=title, split=s, md5hash=d["md5hash"][i],
                                fitz=int(d["fitz"][i]), group=f"G{gt[j] + 1}",
                                true_label=labels[yt[j]],
                                probs=" / ".join(f"{v:.2f}" for v in p[i]),
                                marginal_set=fmt_set(marg[j], labels),
                                mondrian_set=fmt_set(mond[j], labels))
        if len(found) == len(titles):
            break
    df = pd.DataFrame([found[t] for t in titles if t in found])
    df.to_csv(TAB / "qual_sets.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, len(df), figsize=(3.2 * len(df), 4.6))
    for ax, r in zip(np.atleast_1d(axes), df.itertuples()):
        img = load_rgb(r.md5hash)
        if img is not None:
            ax.imshow(center_square(img))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"Type {ROMAN[r.fitz]} ({r.group}), true: {SHORT[r.true_label]}",
                     fontsize=10)
        ax.set_xlabel(f"p = {r.probs}\nMarginal: {r.marginal_set}\nMondrian: {r.mondrian_set}",
                      fontsize=9.5, linespacing=1.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"qual_sets.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# images left out of the figure for presentation reasons (the next-ranked image is used instead)
EXCLUDE = {"a468181a518bae4b2f40c237969c97df"}


def ita_patch_examples(n=4):
    est = pd.read_csv(TAB / "ita_estimates.csv")
    sub = est[(est["group_idx"] == 2) & (est["group_ita_patch"] == 0)
              & est["split"].isin(["cal", "test"])].sort_values("ita_patch", ascending=False)
    # spread the picks over the ITA range instead of taking only the extreme ones
    picks = []
    for i in np.linspace(0, len(sub) - 1, n).astype(int):
        while sub["md5hash"].iloc[i] in EXCLUDE:
            i += 1 if i < len(sub) - 1 else -1
        picks.append(i)
    sub = sub.iloc[picks]
    sub[["md5hash", "fitz", "ita_patch", "ita_skin"]].to_csv(
        TAB / "qual_ita_patches.csv", index=False)

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.9))
    for ax, r in zip(axes, sub.itertuples()):
        img = load_rgb(r.md5hash)
        if img is None:
            continue
        sq = center_square(img)
        s = sq.shape[0]
        half = max(2, int(PATCH_FRAC * s) // 2)
        ax.imshow(sq)
        for fy, fx in PATCH_CENTRES:
            cy, cx = int(fy * s), int(fx * s)
            ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                                   fill=False, ec="yellow", lw=1.6))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"True type {ROMAN[int(r.fitz)]} (G3)", fontsize=10)
        ax.set_xlabel(f"patch ITA = {r.ita_patch:.0f}° → G1\nskin-mask ITA = {r.ita_skin:.0f}°",
                      fontsize=9.5, linespacing=1.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"qual_ita_patches.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(sub[["fitz", "ita_patch", "ita_skin"]].to_string(index=False))


def main():
    cfg = load_config()
    d = load_probs(ROOT / cfg["conformal"]["probs_file"])
    prediction_set_examples(cfg, d)
    ita_patch_examples()


if __name__ == "__main__":
    main()
