"""Per-group coverage and set size.

Results are always reported by the TRUE group, even when calibration used
another grouping (noisy or ITA-estimated). Passing the assigned groups instead
gives the "reported" view that a standard audit would show.
"""
import numpy as np
import pandas as pd


def evaluate(pred_sets, y_true, groups, group_names):
    """Per-group metrics for one run.

    pred_sets  : (n, K) boolean prediction sets
    y_true     : (n,) true labels
    groups     : (n,) group index used for reporting (normally the TRUE group)
    group_names: list of names, index -> name

    Returns (per_group DataFrame, summary dict).
    """
    pred_sets, y_true, groups = np.asarray(pred_sets), np.asarray(y_true), np.asarray(groups)
    covered = pred_sets[np.arange(len(y_true)), y_true]
    size = pred_sets.sum(axis=1)

    rows = []
    for g, name in enumerate(group_names):
        m = groups == g
        rows.append({
            "group": name,
            "n": int(m.sum()),
            "coverage": covered[m].mean() if m.any() else np.nan,
            "set_size": size[m].mean() if m.any() else np.nan,
        })
    per_group = pd.DataFrame(rows)

    cov, sz = per_group["coverage"], per_group["set_size"]
    summary = {
        "coverage_all": covered.mean(),
        "set_size_all": size.mean(),
        "empty_set_rate": (size == 0).mean(),
        "worst_group_coverage": cov.min(),
        "coverage_gap": cov.max() - cov.min(),
        "set_size_gap": sz.max() - sz.min(),
    }
    return per_group, summary


def to_long(per_group, summary, **tags):
    """Flatten one run into long rows (one per group plus one 'all' row) with tags,
    so many runs can be concatenated and aggregated with groupby."""
    df = per_group.copy()
    all_row = {"group": "all", "n": int(per_group["n"].sum()),
               "coverage": summary["coverage_all"], "set_size": summary["set_size_all"]}
    df = pd.concat([df, pd.DataFrame([all_row])], ignore_index=True)
    for k in ("worst_group_coverage", "coverage_gap", "set_size_gap", "empty_set_rate"):
        df[k] = summary[k]
    for k, v in tags.items():
        df[k] = v
    return df


def aggregate(long_df, by):
    """Mean and std over splits for each (by..., group)."""
    metrics = ["coverage", "set_size", "worst_group_coverage", "coverage_gap", "set_size_gap"]
    g = long_df.groupby(list(by) + ["group"], sort=False)[metrics]
    out = g.agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()
