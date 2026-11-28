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
            last = v[v.rho == v.rho.max()].set_index("group")["coverage_mean"]
            worst = last.idxmin()                       # group that ends lowest (true view)
            for g in ["G1", "G2", "G3"]:
                d = v[v.group == g].sort_values("rho")
                ax.fill_between(d.rho, d.coverage_mean - d.coverage_std,
                                d.coverage_mean + d.coverage_std,
                                color=GROUP_COLOR[g], alpha=0.12, lw=0)
                ax.plot(d.rho, d.coverage_mean, lw=2, color=GROUP_COLOR[g],
                        marker=MARKERS[g], ms=6, mec="white", mew=1.5, label=GROUP_LABEL[g])
                if view == "true" and g == worst:        # the headline number only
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


ITA_METHODS = [  # (name in ita_summary.csv, short label, colour); fixed order, never cycled
    ("Marginal", "Marginal", "#9c9c9c"),
    ("Mondrian (true groups)", "Mondrian, true groups", "#257de0"),
    ("Mondrian (ITA patch (literature))", "Mondrian, ITA patch", "#f47230"),
    ("Mondrian (ITA skin-mask)", "Mondrian, ITA skin-mask", "#00b894"),
    ("Mondrian (ITA skin-mask, tuned)", "Mondrian, ITA skin-mask (tuned)", "#f2a600"),
]
ITA_CUTS = [55, 41, 28, 19, 10]          # Kinyanjui et al. thresholds (I|II|III|IV|V|VI)


def plot_ita_distribution():
    df = pd.read_csv(TABLES / "ita_estimates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    types = range(1, 7)
    for ax, col, title in ((axes[0], "ita_patch", "Border patches, max ITA (literature)"),
                           (axes[1], "ita_skin", "Skin mask, median ITA")):
        data = [df.loc[df.fitz == t, col].dropna() for t in types]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": TEXT, "lw": 1.5})
        for box, t in zip(bp["boxes"], types):
            box.set_facecolor(GROUP_COLOR[f"G{(t + 1) // 2}"])
            box.set_edgecolor("white")
            box.set_alpha(0.85)
        for c in ITA_CUTS:
            ax.axhline(c, color=MUTED, lw=0.8, ls=":")
        ax.set_xticks(list(types), ["I", "II", "III", "IV", "V", "VI"])
        ax.set_xlabel("True Fitzpatrick type (dataset label)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Estimated ITA (°)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    handles.append(plt.Line2D([], [], color=MUTED, lw=0.8, ls=":"))
    axes[1].legend(handles, list(GROUP_LABEL.values()) + ["ITA type thresholds"],
                   loc="upper right", fontsize=8)
    fig.suptitle("ITA vs dataset skin type (dotted: Kinyanjui et al. thresholds; "
                 "ITA should fall from left to right)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "ita_distribution")


def plot_ita_confusion():
    df = pd.read_csv(TABLES / "ita_estimates.csv")
    df = df[df.split.isin(["cal", "test"])]
    cols = [("group_ita_patch", "ITA patch (literature)"),
            ("group_ita_skin", "ITA skin-mask"),
            ("group_ita_skin_tuned", "ITA skin-mask, tuned")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    names = ["G1", "G2", "G3"]
    for ax, (col, title) in zip(axes, cols):
        m = pd.crosstab(df.group_idx, df[col]).reindex(index=range(3), columns=range(3), fill_value=0)
        m = m.div(m.sum(axis=1), axis=0).to_numpy()
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=11,
                        color="white" if m[i, j] > 0.55 else TEXT,
                        fontweight="bold" if i == j else "normal")
        agree = (df[col] == df.group_idx).mean()
        ax.set_title(f"{title}\nagreement {agree:.0%}", loc="left", fontsize=11)
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        ax.set_xlabel("ITA-estimated group")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("True group (dataset label)")
    fig.suptitle("Who gets which group? Row-normalized: each row sums to 100% (cal + test, n = 1494)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "ita_confusion")


def plot_ita_coverage():
    summ = pd.read_csv(TABLES / "ita_summary.csv")
    groups = ["G1", "G2", "G3"]
    for score in summ["score"].unique():
        s = summ[(summ.score == score) & (summ.group != "all")]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True,
                                 gridspec_kw={"width_ratios": [5, 3]})
        for ax, view, methods, title in (
                (axes[0], "true", ITA_METHODS, "Actual coverage (by true group)"),
                (axes[1], "reported", ITA_METHODS[2:], "Reported coverage (by ITA group)")):
            k = len(methods)
            w = 0.8 / k
            for i, (name, label, color) in enumerate(methods):
                m = s[(s.method == name) & (s.view == view)].set_index("group").loc[groups]
                x = [j + (i - (k - 1) / 2) * w for j in range(3)]
                ax.errorbar(x, m.coverage_mean, yerr=m.coverage_std, fmt="o", ms=8,
                            color=color, mec="white", mew=1.5, capsize=2.5,
                            elinewidth=1.1, label=label, zorder=3)
            target_line(ax)
            ax.set_xticks(range(3), [GROUP_LABEL[g] if view == "true" else f"assigned {g}"
                                     for g in groups])
            ax.set_title(title, loc="left")
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Coverage")
        axes[0].set_ylim(0.78, 1.0)
        axes[0].legend(loc="lower right", fontsize=8, ncol=2)
        fig.suptitle(f"Mondrian CP with ITA-estimated skin groups ({score.upper()}, α = 0.1, "
                     f"mean ± sd over splits)", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        save(fig, f"ita_coverage_{score}")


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
    if not tag and (TABLES / "ita_estimates.csv").exists():
        plot_ita_distribution()
        plot_ita_confusion()
    if not tag and (TABLES / "ita_summary.csv").exists():
        plot_ita_coverage()


if __name__ == "__main__":
    main()
