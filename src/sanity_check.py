"""Sanity checks for the conformal code on fake softmax outputs.

    python src/sanity_check.py            # run checks
    python src/sanity_check.py --write    # also save results/probs/fake.npz

The fake data mimics the real cal+test set: 3 classes, group sizes as in
Fitzpatrick17k (Atlas subset), and a model that is less confident / less
accurate on darker skin (G3), so marginal CP under-covers G3.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformal import conformal_quantile, score_matrix  # noqa: E402
from experiments import Runner, load_config, run_base, run_noise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make_fake(seed=0, sizes=(328, 832, 334), signal=(2.5, 2.0, 0.8)):
    """Fake model: logits = signal_g * onehot(y) + N(0, 1). Probabilities are
    over-confident for G1/G2 relative to G3, which is what makes the groups differ."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(3), sizes)
    y = rng.choice(3, size=len(g), p=[0.72, 0.10, 0.18])
    logits = rng.normal(size=(len(g), 3))
    logits[np.arange(len(g)), y] += np.asarray(signal)[g]
    logits *= 1.5                                    # sharpen -> miscalibrated
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return {"y": y, "group_idx": g, "fitz": 2 * g + 1, "probs": p.astype(np.float32),
            "labels": np.array(["non-neoplastic", "benign", "malignant"]),
            "groups": np.array(["G1", "G2", "G3"]),
            "md5hash": np.array([f"fake{i}" for i in range(len(g))]),
            "split": np.array(["cal"] * len(g))}


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        check.failed += 1


check.failed = 0


def unit_tests():
    # quantile: n=9, alpha=0.1 -> rank ceil(10*0.9)=9 -> largest score
    check("quantile rank", conformal_quantile(np.arange(1, 10), 0.1) == 9)
    check("quantile inf for tiny n", np.isinf(conformal_quantile(np.arange(5), 0.1)))

    # APS score by brute force
    p = np.array([[0.2, 0.5, 0.3]])
    s = score_matrix(p, "aps")
    check("APS non-randomized", np.allclose(s, [[1.0, 0.5, 0.8]]), s.round(3).tolist())
    s = score_matrix(p, "aps", u=np.array([1.0]))
    check("APS randomized u=1", np.allclose(s, [[0.8, 0.0, 0.5]]), s.round(3).tolist())
    s = score_matrix(p, "raps", k_reg=1, lam=0.1)
    check("RAPS penalty", np.allclose(s, [[1.2, 0.5, 0.9]]), s.round(3).tolist())


def experiment_tests(d, n_splits=50):
    cfg = load_config()
    cfg["noise"]["rates"] = [0.0, 0.2, 0.4]
    r = Runner(cfg, d, n_splits)
    target = 1 - r.alpha
    tol = 0.02

    _, base = run_base(r)
    print(base[["method", "score", "group", "coverage_mean", "set_size_mean"]]
          .round(3).to_string(index=False))
    for score in r.scores:
        b = base[base.score == score].set_index(["method", "group"])
        cov = b["coverage_mean"]
        check(f"{score}: marginal overall ~= 0.9", abs(cov["marginal", "all"] - target) < tol,
              f"{cov['marginal', 'all']:.3f}")
        for gname in r.names:
            c = cov["mondrian", gname]
            check(f"{score}: mondrian {gname} >= 0.9 - tol", c > target - tol, f"{c:.3f}")
        check(f"{score}: marginal under-covers G3 (fake model is worse there)",
              cov["marginal", "G3"] < target - tol, f"{cov['marginal', 'G3']:.3f}")

    long, noise = run_noise(r, cfg)
    n = noise[noise.score == "aps"].set_index(["noise_model", "rho", "view", "group"])
    base_aps = base[(base.method == "mondrian") & (base.score == "aps")].set_index("group")
    for gname in r.names:
        a, b = n.loc[("asymmetric", 0.0, "true", gname), "coverage_mean"], base_aps.loc[gname, "coverage_mean"]
        check(f"rho=0 equals Mondrian ({gname})", np.isclose(a, b), f"{a:.4f} vs {b:.4f}")
    for gname in r.names:
        c = n.loc[("asymmetric", 0.4, "reported", gname), "coverage_mean"]
        check(f"reported coverage stays ~0.9 at rho=0.4 ({gname})", abs(c - target) < 0.04, f"{c:.3f}")
    c = n.loc[("asymmetric", 0.4, "true", "G3"), "coverage_mean"]
    check("true G3 coverage drops under asymmetric noise", c < target - tol, f"{c:.3f}")
    fr = long[(long.noise_model == "symmetric") & (long.rho == 0.4)]["observed_flip_rate"].mean()
    check("symmetric observed flip rate ~= rho", abs(fr - 0.4) < 0.02, f"{fr:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    unit_tests()
    d = make_fake()
    experiment_tests(d)
    if args.write:
        out = ROOT / "results/probs/fake.npz"
        np.savez_compressed(out, **d)
        print(f"wrote {out}")
    print(f"\n{check.failed} check(s) failed" if check.failed else "\nAll checks passed.")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
