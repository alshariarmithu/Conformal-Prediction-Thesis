"""Group-label noise injection (asymmetric and symmetric).

Groups are indices 0 = G1 (lighter), 1 = G2, 2 = G3 (darker).

asymmetric ("realistic"): with probability rho, an example is assigned a LIGHTER
    group than its true one, chosen uniformly among the lighter groups
    (G3 -> G2 or G1, G2 -> G1). G1 cannot get lighter, so it is never flipped.
symmetric (comparison): with probability rho, the group is replaced by a
    uniformly chosen OTHER group.
"""
import numpy as np


def corrupt_groups(groups, rho, model, rng, n_groups=3):
    groups = np.asarray(groups)
    noisy = groups.copy()
    if rho <= 0:
        return noisy
    flip = rng.uniform(size=len(groups)) < rho

    if model == "asymmetric":
        for i in np.flatnonzero(flip & (groups > 0)):
            noisy[i] = rng.integers(0, groups[i])            # any lighter group
    elif model == "symmetric":
        for i in np.flatnonzero(flip):
            others = [g for g in range(n_groups) if g != groups[i]]
            noisy[i] = rng.choice(others)
    else:
        raise ValueError(f"unknown noise model: {model}")
    return noisy


def confusion(true_groups, assigned_groups, n_groups=3):
    """Row-normalized confusion matrix M[g, h] = P(assigned = h | true = g)."""
    m = np.zeros((n_groups, n_groups))
    np.add.at(m, (np.asarray(true_groups), np.asarray(assigned_groups)), 1)
    return m / np.maximum(m.sum(axis=1, keepdims=True), 1)
