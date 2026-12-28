"""Distance-2 graph-colored sparse Hessian evaluation + fill-reducing RCM Cholesky."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee


def greedy_distance2_coloring(q: int, rows: np.ndarray, cols: np.ndarray) -> List[np.ndarray]:
    """
    Distance-2 graph coloring (Curtis-Powell-Reid 1974 / Gebremedhin et al. 2005) for exact
    direct recovery of a sparse symmetric Hessian H via directional gradients.
    """
    if q == 0:
        return []
    r_arr = np.atleast_1d(np.asarray(rows, dtype=np.int64))
    c_arr = np.atleast_1d(np.asarray(cols, dtype=np.int64))
    adj1: List[set] = [set() for _ in range(q)]
    for r, c in zip(r_arr.tolist(), c_arr.tolist()):
        if r != c and 0 <= r < q and 0 <= c < q:
            adj1[r].add(c)
            adj1[c].add(r)

    adj2: List[set] = [set(adj1[u]) for u in range(q)]
    for u in range(q):
        for w in adj1[u]:
            adj2[u].update(adj1[w])
        adj2[u].discard(u)

    order = sorted(range(q), key=lambda i: len(adj2[i]), reverse=True)
    color_of = [-1] * q
    groups: List[List[int]] = []
    for v in order:
        used = {color_of[nb] for nb in adj2[v] if color_of[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        color_of[v] = c
        if c == len(groups):
            groups.append([])
        groups[c].append(v)
    return [np.array(sorted(g), dtype=np.int64) for g in groups]


def eval_colored_hessian(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    u: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    color_groups: List[np.ndarray],
    g0: Optional[np.ndarray] = None,
    eps: float = 1e-4,
) -> np.ndarray:
    """Evaluate symmetric Hessian H(u) in len(color_groups) forward-difference gradient calls."""
    q = len(u)
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if g0 is None:
        g0 = grad_fn(u)

    r_arr = np.atleast_1d(np.asarray(rows, dtype=np.int64))
    c_arr = np.atleast_1d(np.asarray(cols, dtype=np.int64))
    nbrs: List[List[int]] = [[] for _ in range(q)]
    for r, c in zip(r_arr.tolist(), c_arr.tolist()):
        if 0 <= r < q and 0 <= c < q:
            nbrs[r].append(c)

    H = np.zeros((q, q), dtype=np.float64)
    for grp in color_groups:
        u_p = u.copy()
        steps = eps * (1.0 + np.abs(u[grp]))
        u_p[grp] += steps
        gp = grad_fn(u_p)
        dg = gp - g0
        step_map = {int(j): float(s) for j, s in zip(grp.tolist(), steps.tolist())}
        grp_set = set(step_map.keys())
        for j in grp.tolist():
            hj = step_map[j]
            H[j, j] = dg[j] / hj
            for i in nbrs[j]:
                if i != j and i not in grp_set:
                    H[i, j] = dg[i] / hj
    return 0.5 * (H + H.T)


def rcm_cholesky(H: np.ndarray, ridge: float = 1e-8) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Single fill-reducing RCM permutation + positive-definite lower Cholesky factorization.
    Returns (L_perm, perm, logdet_H) where P (H + ridge*I) P^T = L_perm L_perm^T.
    Draws in original coordinates are sampled via delta[perm] = solve_triangular(L_perm.T, eps).
    """
    q = H.shape[0]
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), 0.0

    H_pd = 0.5 * (H + H.T) + ridge * np.eye(q)
    sp_pat = sparse.csr_matrix(np.abs(H_pd) > 1e-13)
    perm = reverse_cuthill_mckee(sp_pat, symmetric_mode=True).astype(np.int64)
    H_perm = H_pd[np.ix_(perm, perm)]

    jitter = 0.0
    for _ in range(6):
        try:
            L_perm = linalg.cholesky(H_perm + jitter * np.eye(q), lower=True)
            break
        except linalg.LinAlgError:
            jitter = 1e-6 if jitter == 0.0 else jitter * 10.0
    else:
        eigvals, eigvecs = np.linalg.eigh(H_perm)
        H_perm = eigvecs @ np.diag(np.maximum(eigvals, 1e-4)) @ eigvecs.T
        L_perm = linalg.cholesky(H_perm, lower=True)

    logdet_H = float(2.0 * np.sum(np.log(np.diag(L_perm))))
    return L_perm, perm, logdet_H


def sample_from_rcm_cholesky(
    L_perm: np.ndarray, perm: np.ndarray, mean: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample [n_draws, q] from N(mean, (P^T L_perm L_perm^T P)^{-1}) without re-factoring."""
    q = len(mean)
    if q == 0:
        return np.zeros((n_draws, 0), dtype=np.float64)
    eps = rng.standard_normal((q, n_draws))
    delta_perm = linalg.solve_triangular(L_perm.T, eps, lower=False)  # [q, n_draws]
    delta_orig = np.empty_like(delta_perm)
    delta_orig[perm, :] = delta_perm
    return mean[None, :] + delta_orig.T
