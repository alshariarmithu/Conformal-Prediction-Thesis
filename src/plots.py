"""Figures for slides (PNG) and thesis (PDF), from the CSVs in results/tables/.

    python src/plots.py [--tag fake]

Produces in results/figures/:
    dataset_fitzpatrick       images per Fitzpatrick type (usable subset)
    base_<score>              coverage and set size per group, Marginal vs Mondrian
    noise_<model>_<score>     reported vs true coverage as group noise grows
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES, FIGS = ROOT / "results/tables", ROOT / "results/figures"

# first three slots of the validated categorical palette (all-pairs safe)
GROUP_COLOR = {"G1": "#257de0", "G2": "#f47230", "G3": "#00b894"}
GROUP_LABEL = {"G1": "G1 (I–II)", "G2": "G2 (III–IV)", "G3": "G3 (V–VI)"}
METHOD_COLOR = {"marginal": "#9c9c9c", "mondrian": "#257de0"}
MARKERS = {"G1": "o", "G2": "s", "G3": "^"}           # secondary encoding
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TARGET = 0.9

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.png/.pdf")


def target_line(ax):
    """Dashed 90% line; it is named in the legend (label='90% target')."""
    ax.axhline(TARGET, ls="--", lw=1.2, color=TEXT, zorder=1, label="90% target")


# ----------------------------------------------------------------------------
def plot_dataset():
    frames = [pd.read_csv(ROOT / f"data/splits/{s}.csv") for s in ("train", "val", "cal", "test")]
    df = pd.concat(frames)
    counts = df["fitz"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    colors = [GROUP_COLOR[f"G{(f + 1) // 2}"] for f in counts.index]
    bars = ax.bar([f"{['I','II','III','IV','V','VI'][f - 1]}" for f in counts.index],
                  counts.values, color=colors, width=0.7, edgecolor="white", linewidth=2)
    ax.bar_label(bars, padding=2, fontsize=9, color=MUTED)
    ax.set_xlabel("Fitzpatrick skin type")
    ax.set_ylabel("Images")
    ax.set_title(f"Usable Fitzpatrick17k images (n = {len(df)})", loc="left")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    ax.legend(handles, GROUP_LABEL.values(), loc="upper right", fontsize=9)
    save(fig, "dataset_fitzpatrick")


def plot_base(tag):
    summ = pd.read_csv(TABLES / f"base_summary{tag}.csv")
    groups = ["G1", "G2", "G3"]
    for score in summ["score"].unique():
        s = summ[summ.score == score]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        w = 0.38
        for i, method in enumerate(["marginal", "mondrian"]):
            m = s[s.method == method].set_index("group").loc[groups]
            x = [j + (i - 0.5) * w for j in range(len(groups))]
            a1.errorbar(x, m["coverage_mean"], yerr=m["coverage_std"], fmt="o", ms=9,
                        color=METHOD_COLOR[method], mec="white", mew=1.5, capsize=3,
                        elinewidth=1.2, label=method.capitalize(), zorder=3)
            a2.bar(x, m["set_size_mean"], w, yerr=m["set_size_std"], capsize=3,
                   color=METHOD_COLOR[method], edgecolor="white", linewidth=2,
                   error_kw={"elinewidth": 1, "ecolor": TEXT}, label=method.capitalize())
        for ax in (a1, a2):
            ax.set_xticks(range(len(groups)), [GROUP_LABEL[g] for g in groups])
            ax.grid(axis="x", visible=False)
        lo = min(0.7, s[s.group != "all"]["coverage_mean"].min() - 0.05)
        a1.set_ylim(lo, 1.0)
        target_line(a1)
        a1.set_ylabel("Coverage (by true group)")
        a1.set_title("Coverage", loc="left")
        a2.set_ylabel("Average set size")
        a2.set_title("Set size", loc="left")
        a1.legend(loc="lower left", ncol=2, fontsize=9)
        fig.suptitle(f"Marginal vs Mondrian CP ({score.upper()}, α = 0.1, mean ± sd over splits)",
                     x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        save(fig, f"base_{score}{tag}")


def plot_noise(tag):
    summ = pd.read_csv(TABLES / f"noise_summary{tag}.csv")
    summ = summ[summ.group != "all"]
    for (model, score), s in summ.groupby(["noise_model", "score"]):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        lo = min(0.7, s["coverage_mean"].min() - 0.05)
        for ax, view, title in ((axes[0], "reported", "Reported (by assigned group)"),
                                (axes[1], "true", "Actual (by true group)")):
            v = s[s.view == view]
            for g in ["G1", "G2", "G3"]:
                d = v[v.group == g].sort_values("rho")
                ax.fill_between(d.rho, d.coverage_mean - d.coverage_std,
                                d.coverage_mean + d.coverage_std,
                                color=GROUP_COLOR[g], alpha=0.12, lw=0)
                ax.plot(d.rho, d.coverage_mean, lw=2, color=GROUP_COLOR[g],
                        marker=MARKERS[g], ms=6, mec="white", mew=1.5, label=GROUP_LABEL[g])
                if view == "true" and g == "G3":         # the headline number only
                    ax.annotate(f"{d.coverage_mean.iloc[-1]:.1%}",
                                (d.rho.iloc[-1], d.coverage_mean.iloc[-1]),
                                xytext=(6, -2), textcoords="offset points", va="center",
                                fontsize=10, color=TEXT, fontweight="bold")
            target_line(ax)
            ax.set_title(title, loc="left")
            ax.set_xlabel("Group-label noise rate ρ")
            ax.set_ylim(lo, 1.0)
            ax.set_xlim(-0.01, s.rho.max() + 0.07)
        axes[0].set_ylabel("Coverage")
        axes[0].legend(loc="lower left", fontsize=9)
        fig.suptitle(f"Mondrian CP with {model} group noise ({score.upper()}, α = 0.1)",
                     x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        save(fig, f"noise_{model}_{score}{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    plot_dataset()
    if (TABLES / f"base_summary{tag}.csv").exists():
        plot_base(tag)
    if (TABLES / f"noise_summary{tag}.csv").exists():
        plot_noise(tag)


if __name__ == "__main__":
    main()
