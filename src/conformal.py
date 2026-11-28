"""APS and RAPS conformity scores; marginal and Mondrian (group-conditional) calibration.

Written from the definitions in:
  - Romano, Sesia, Candes (2020), APS
  - Angelopoulos, Bates, Malik, Jordan (2021), RAPS
  - Vovk et al. (2005) / Romano et al. (2020), Mondrian / equalized-coverage CP
The RAPS reference code (external/conformal_classification) was only read to
cross-check the score definition.

Convention: a label y is included in the prediction set of x iff s(x, y) <= q_hat,
where s is the conformity score (larger = less conforming). For each example we
compute the score of *every* label at once (an (n, K) matrix), so calibration and
prediction use exactly the same function.
"""
import numpy as np


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def score_matrix(probs, method="aps", u=None, k_reg=1, lam=0.0):
    """Conformity score s(x, y) for every example and every label.

    probs : (n, K) softmax probabilities
    method: "aps" or "raps"
    u     : (n,) uniform(0,1) draws for the randomized version, or None for the
            non-randomized version. The same u_i is used for all labels of example i.
    k_reg, lam: RAPS regularization; label at (1-indexed) rank r gets an extra
            penalty lam * max(0, r - k_reg). Ignored for APS.

    Returns an (n, K) array in the ORIGINAL label order.
    """
    probs = np.asarray(probs, dtype=np.float64)
    n, k = probs.shape
    order = np.argsort(-probs, axis=1, kind="stable")          # labels sorted by prob, desc
    p_sorted = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(p_sorted, axis=1)                           # mass up to and incl. rank r

    if method == "raps":
        ranks = np.arange(1, k + 1)
        cum = cum + lam * np.maximum(0, ranks - k_reg)[None, :]
    elif method != "aps":
        raise ValueError(f"unknown score method: {method}")

    if u is not None:                                           # randomized: remove U * own mass
        cum = cum - np.asarray(u)[:, None] * p_sorted

    scores = np.empty_like(cum)
    np.put_along_axis(scores, order, cum, axis=1)              # back to original label order
    return scores


def true_label_scores(score_mat, y):
    return score_mat[np.arange(len(y)), np.asarray(y)]


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def conformal_quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest calibration score.

    Returns +inf when n is too small for the requested level (the set must then
    contain every label to keep the guarantee).
    """
    scores = np.sort(np.asarray(scores))
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or rank > n:
        return np.inf
    return scores[rank - 1]


def calibrate_marginal(cal_scores, alpha):
    """One threshold from all calibration examples."""
    return conformal_quantile(cal_scores, alpha)


def calibrate_mondrian(cal_scores, cal_groups, alpha, n_groups):
    """One threshold per group: q_g from the calibration examples assigned to g.

    `cal_groups` are whatever group labels calibration uses (true, noisy or
    estimated). Returns an array of length n_groups.
    """
    cal_scores, cal_groups = np.asarray(cal_scores), np.asarray(cal_groups)
    return np.array([conformal_quantile(cal_scores[cal_groups == g], alpha)
                     for g in range(n_groups)])


def predict_sets(test_score_mat, thresholds):
    """Boolean (n, K) prediction-set matrix.

    thresholds: a scalar (marginal) or an (n,) array with each test example's
    threshold (Mondrian: q[assigned_group]).
    """
    t = np.asarray(thresholds, dtype=np.float64)
    if t.ndim == 0:
        return test_score_mat <= t
    return test_score_mat <= t[:, None]


# ----------------------------------------------------------------------------
# Convenience wrappers used by the experiments
# ----------------------------------------------------------------------------
def marginal_cp(cal_probs, cal_y, test_probs, alpha, method="aps",
                rng=None, randomized=True, **score_kw):
    u_cal, u_test = _draws(rng, randomized, len(cal_y), len(test_probs))
    s_cal = true_label_scores(score_matrix(cal_probs, method, u_cal, **score_kw), cal_y)
    q = calibrate_marginal(s_cal, alpha)
    return predict_sets(score_matrix(test_probs, method, u_test, **score_kw), q)


def mondrian_cp(cal_probs, cal_y, cal_groups, test_probs, test_groups, alpha,
                n_groups, method="aps", rng=None, randomized=True, **score_kw):
    """Calibrate per group on `cal_groups`; each test example uses the threshold
    of its *assigned* group `test_groups` (which may differ from its true group)."""
    u_cal, u_test = _draws(rng, randomized, len(cal_y), len(test_probs))
    s_cal = true_label_scores(score_matrix(cal_probs, method, u_cal, **score_kw), cal_y)
    q = calibrate_mondrian(s_cal, cal_groups, alpha, n_groups)
    return predict_sets(score_matrix(test_probs, method, u_test, **score_kw),
                        q[np.asarray(test_groups)])


def _draws(rng, randomized, n_cal, n_test):
    if not randomized:
        return None, None
    rng = np.random.default_rng() if rng is None else rng
    return rng.uniform(size=n_cal), rng.uniform(size=n_test)
