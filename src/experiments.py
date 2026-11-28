"""Conformal experiments on a saved softmax file (runs on CPU in seconds).

    python src/experiments.py base     # Phase 3: Marginal vs Mondrian (true groups)
    python src/experiments.py noise    # Phase 4A: Mondrian on noisy groups (RQ1)
    python src/experiments.py all

Options: --probs <npz> (default from config), --tag <name> (suffix for output files),
--n-splits N.

Protocol: the cal and test rows of the .npz are merged and re-split 50/50 at
random, stratified by TRUE group, n_splits times (seed = config seed + split).
Within one split every method uses the same randomization draws, so the
comparison between methods is paired and rho = 0 reproduces Mondrian exactly.

Outputs in results/tables/:
    base_long[_tag].csv / base_summary[_tag].csv
    noise_long[_tag].csv / noise_summary[_tag].csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformal import marginal_cp, mondrian_cp  # noqa: E402
from evaluate import aggregate, evaluate, to_long  # noqa: E402
from noise import corrupt_groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "configs/default.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_probs(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def resplit(groups, seed):
    """Random 50/50 cal/test split of all rows, stratified by group."""
    rng = np.random.default_rng(seed)
    cal = []
    for g in np.unique(groups):
        idx = rng.permutation(np.flatnonzero(groups == g))
        cal.append(idx[: len(idx) // 2])
    cal = np.sort(np.concatenate(cal))
    test = np.setdiff1d(np.arange(len(groups)), cal)
    return cal, test


class Runner:
    def __init__(self, cfg, d, n_splits=None):
        c = cfg["conformal"]
        self.alpha, self.scores = c["alpha"], c["scores"]
        self.randomized = c.get("randomized", True)
        self.raps_kw = {"k_reg": c["raps"]["k_reg"], "lam": c["raps"]["lam"]}
        self.n_splits = n_splits or c["n_splits"]
        self.seed = cfg["seed"]
        self.d = d
        self.names = [str(g) for g in d["groups"]]
        self.k = len(self.names)

    def splits(self):
        for s in range(self.n_splits):
            cal, test = resplit(self.d["group_idx"], self.seed + s)
            yield s, cal, test

    def _kw(self, score):
        return self.raps_kw if score == "raps" else {}

    def _rng(self, s):
        # identical draws for every method within a split -> paired comparison
        return np.random.default_rng(10_000 + self.seed + s)

    def marginal(self, cal, test, score, s):
        p, y = self.d["probs"], self.d["y"]
        return marginal_cp(p[cal], y[cal], p[test], self.alpha, score,
                           rng=self._rng(s), randomized=self.randomized, **self._kw(score))

    def mondrian(self, cal, test, g_cal, g_test, score, s):
        p, y = self.d["probs"], self.d["y"]
        return mondrian_cp(p[cal], y[cal], g_cal, p[test], g_test, self.alpha, self.k,
                           score, rng=self._rng(s), randomized=self.randomized,
                           **self._kw(score))

    def eval(self, sets, test, groups, **tags):
        pg, sm = evaluate(sets, self.d["y"][test], groups, self.names)
        return to_long(pg, sm, **tags)


# ----------------------------------------------------------------------------
def run_base(r):
    g = r.d["group_idx"]
    rows = []
    for s, cal, test in r.splits():
        for score in r.scores:
            sets = r.marginal(cal, test, score, s)
            rows.append(r.eval(sets, test, g[test], method="marginal", score=score, split=s))
            sets = r.mondrian(cal, test, g[cal], g[test], score, s)
            rows.append(r.eval(sets, test, g[test], method="mondrian", score=score, split=s))
    long = pd.concat(rows, ignore_index=True)
    return long, aggregate(long, by=["method", "score"])


def run_noise(r, cfg):
    g = r.d["group_idx"]
    rates, models = cfg["noise"]["rates"], cfg["noise"]["models"]
    rows = []
    for s, cal, test in r.splits():
        for mi, model in enumerate(models):
            for ri, rho in enumerate(rates):
                rng = np.random.default_rng([r.seed, s, mi, ri])
                g_cal = corrupt_groups(g[cal], rho, model, rng, r.k)
                g_test = corrupt_groups(g[test], rho, model, rng, r.k)
                flip_rate = np.concatenate([g_cal != g[cal], g_test != g[test]]).mean()
                for score in r.scores:
                    sets = r.mondrian(cal, test, g_cal, g_test, score, s)
                    tags = dict(noise_model=model, rho=rho, score=score, split=s,
                                observed_flip_rate=flip_rate)
                    rows.append(r.eval(sets, test, g[test], view="true", **tags))
                    rows.append(r.eval(sets, test, g_test, view="reported", **tags))
    long = pd.concat(rows, ignore_index=True)
    return long, aggregate(long, by=["noise_model", "rho", "score", "view"])


ITA_ESTIMATORS = {                     # column in ita_estimates.csv -> display name
    "group_ita_patch": "ITA patch (literature)",
    "group_ita_skin": "ITA skin-mask",
    "group_ita_skin_tuned": "ITA skin-mask, tuned",
}


def run_ita(r, ita_csv):
    """Mondrian calibrated on ITA-estimated groups, evaluated by true groups.
    Marginal and Mondrian-with-true-groups are included as reference rows."""
    ita = pd.read_csv(ita_csv).set_index("md5hash")
    md5 = pd.Index(r.d["md5hash"].astype(str))
    missing = ~md5.isin(ita.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} rows of the softmax file have no ITA estimate")
    g = r.d["group_idx"]
    est = {col: ita.loc[md5, col].to_numpy(int) for col in ITA_ESTIMATORS}
    rows = []
    for s, cal, test in r.splits():
        for score in r.scores:
            sets = r.marginal(cal, test, score, s)
            rows.append(r.eval(sets, test, g[test], method="Marginal", score=score,
                               split=s, view="true"))
            sets = r.mondrian(cal, test, g[cal], g[test], score, s)
            rows.append(r.eval(sets, test, g[test], method="Mondrian (true groups)",
                               score=score, split=s, view="true"))
            for col, name in ITA_ESTIMATORS.items():
                ga = est[col]
                sets = r.mondrian(cal, test, ga[cal], ga[test], score, s)
                rows.append(r.eval(sets, test, g[test], method=f"Mondrian ({name})",
                                   score=score, split=s, view="true"))
                rows.append(r.eval(sets, test, ga[test], method=f"Mondrian ({name})",
                                   score=score, split=s, view="reported"))
    long = pd.concat(rows, ignore_index=True)
    return long, aggregate(long, by=["method", "score", "view"])


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["base", "noise", "ita", "all"])
    ap.add_argument("--ita", default=ROOT / "results/tables/ita_estimates.csv")
    ap.add_argument("--probs", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-splits", type=int, default=None)
    ap.add_argument("--config", default=ROOT / "configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    probs_path = Path(args.probs or ROOT / cfg["conformal"]["probs_file"])
    d = load_probs(probs_path)
    r = Runner(cfg, d, args.n_splits)
    print(f"{probs_path.name}: n={len(d['y'])}, alpha={r.alpha}, splits={r.n_splits}, "
          f"group sizes={np.bincount(d['group_idx']).tolist()}")

    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    sfx = f"_{args.tag}" if args.tag else ""
    pd.set_option("display.width", 200)

    if args.which in ("base", "all"):
        long, summ = run_base(r)
        long.to_csv(tables / f"base_long{sfx}.csv", index=False)
        summ.to_csv(tables / f"base_summary{sfx}.csv", index=False)
        print("\n== Base reproduction (by true group) ==")
        print(summ[["method", "score", "group", "coverage_mean", "coverage_std",
                    "set_size_mean", "set_size_std"]].round(3).to_string(index=False))

    if args.which in ("noise", "all"):
        long, summ = run_noise(r, cfg)
        long.to_csv(tables / f"noise_long{sfx}.csv", index=False)
        summ.to_csv(tables / f"noise_summary{sfx}.csv", index=False)
        view = summ[(summ.score == r.scores[0]) & (summ.group != "all")]
        piv = view.pivot_table(index=["noise_model", "view", "group"], columns="rho",
                               values="coverage_mean", sort=False)
        print(f"\n== Noise audit, Mondrian {r.scores[0].upper()} coverage ==")
        print(piv.round(3).to_string())

    if args.which == "ita" or (args.which == "all" and Path(args.ita).exists()):
        long, summ = run_ita(r, args.ita)
        long.to_csv(tables / f"ita_long{sfx}.csv", index=False)
        summ.to_csv(tables / f"ita_summary{sfx}.csv", index=False)
        piv = summ[summ.group != "all"].pivot_table(
            index=["score", "method", "view"], columns="group",
            values=["coverage_mean", "set_size_mean"], sort=False)
        print("\n== ITA audit (Mondrian calibrated on ITA groups) ==")
        print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
