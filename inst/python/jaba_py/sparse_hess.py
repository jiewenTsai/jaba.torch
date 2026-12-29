"""
Sparse Hessian coloring (Curtis-Powell-Reid Distance-2), automatic PyTorch sparsity
probing, and single-pass Reverse Cuthill-McKee Cholesky factorization + sampling.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee


def greedy_distance2_coloring(
    q: int,
    rows: np.ndarray,
    cols: np.ndarray,
) -> List[np.ndarray]:
    """
    Distance-2 graph coloring (Curtis-Powell-Reid) for symmetric sparse Hessian recovery.
    Two columns (j1, j2) share a color iff they are neither adjacent nor share any
    common neighbor in the Hessian sparsity graph.
    """
    if q == 0:
        return []

    adj: List[set[int]] = [set() for _ in range(q)]
    for r, c in zip(rows, cols):
        ri, ci = int(r), int(c)
        if 0 <= ri < q and 0 <= ci < q and ri != ci:
            adj[ri].add(ci)
            adj[ci].add(ri)

    order = sorted(range(q), key=lambda i: len(adj[i]), reverse=True)
    color = np.full(q, -1, dtype=np.int64)
    n_colors = 0

    for v in order:
        forbidden = set()
        for nb in adj[v]:
            if color[nb] >= 0:
                forbidden.add(int(color[nb]))
            for nb2 in adj[nb]:
                if nb2 != v and color[nb2] >= 0:
                    forbidden.add(int(color[nb2]))
        c = 0
        while c in forbidden:
            c += 1
        color[v] = c
        if c >= n_colors:
            n_colors = c + 1

    return [np.where(color == c)[0] for c in range(n_colors)]


def probe_hessian_sparsity(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    x_probe: np.ndarray,
    tol: float = 1e-10,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Automatically detect non-zero Hessian sparsity pattern (rows, cols) for native Python models."""
    q = len(x_probe)
    if q == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    g0 = np.asarray(grad_fn(x_probe), dtype=np.float64)
    row_list: List[int] = []
    col_list: List[int] = []
    for j in range(q):
        dx = np.zeros(q, dtype=np.float64)
        dx[j] = eps
        g1 = np.asarray(grad_fn(x_probe + dx), dtype=np.float64)
        col_j = (g1 - g0) / eps
        nz = np.where(np.abs(col_j) > tol)[0]
        row_list.append(j)
        col_list.append(j)
        for r in nz:
            ri = int(r)
            if ri != j:
                row_list.append(ri)
                col_list.append(j)
    return np.asarray(row_list, dtype=np.int64), np.asarray(col_list, dtype=np.int64)


def eval_colored_hessian(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    color_groups: List[np.ndarray],
    eps: float = 1e-5,
    g0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate exact symmetric sparse Hessian using `len(color_groups)` gradient passes."""
    q = len(x)
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if g0 is None:
        g0 = np.asarray(grad_fn(x), dtype=np.float64)

    adj: List[set[int]] = [set([i]) for i in range(q)]
    for r, c in zip(rows, cols):
        ri, ci = int(r), int(c)
        if 0 <= ri < q and 0 <= ci < q:
            adj[ri].add(ci)
            adj[ci].add(ri)

    H = np.zeros((q, q), dtype=np.float64)
    for grp in color_groups:
        dx = np.zeros(q, dtype=np.float64)
        dx[grp] = eps
        g1 = np.asarray(grad_fn(x + dx), dtype=np.float64)
        diff = (g1 - g0) / eps
        for j in grp:
            for r in adj[int(j)]:
                H[r, int(j)] = diff[r]

    return 0.5 * (H + H.T)


def rcm_cholesky(
    H: np.ndarray,
    min_eig: float = 1e-6,
    return_info: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray, float], Tuple[np.ndarray, np.ndarray, float, float]]:
    """Single-pass Reverse Cuthill-McKee permutation + Cholesky of H[perm, perm]."""
    q = H.shape[0]
    if q == 0:
        if return_info:
            return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), 0.0, 0.0
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), 0.0

    H_sym = 0.5 * (H + H.T)
    nz = sparse.csr_matrix(np.abs(H_sym) > 1e-12)
    perm = reverse_cuthill_mckee(nz, symmetric_mode=True).astype(np.int64)
    Hp = H_sym[np.ix_(perm, perm)]

    jitter = 0.0
    max_jitter = max(float(min_eig) * 1e3, 1e-3)
    for _ in range(5):
        if jitter > max_jitter:
            break
        try:
            A = Hp if jitter == 0.0 else (Hp + jitter * np.eye(q, dtype=np.float64))
            L_perm = linalg.cholesky(A, lower=True)
            logdet = 2.0 * float(np.sum(np.log(np.diag(L_perm))))
            if return_info:
                return L_perm, perm, logdet, float(jitter)
            return L_perm, perm, logdet
        except linalg.LinAlgError:
            jitter = min_eig if jitter == 0.0 else jitter * 10.0

    evals, evecs = linalg.eigh(Hp)
    damping = float(max(0.0, float(min_eig) - float(evals[0])))
    evals_clamped = np.maximum(evals, min_eig)
    Hp_pd = (evecs * evals_clamped[None, :]) @ evecs.T
    L_perm = linalg.cholesky(0.5 * (Hp_pd + Hp_pd.T), lower=True)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L_perm))))
    if return_info:
        return L_perm, perm, logdet, damping
    return L_perm, perm, logdet


def sample_from_rcm_cholesky(
    L_perm: np.ndarray,
    perm: np.ndarray,
    mean: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw [n_draws, q] from N(mean, H^{-1}) directly via triangular solve."""
    q = len(mean)
    if q == 0:
        return np.zeros((n_draws, 0), dtype=np.float64)
    eps = rng.standard_normal((q, n_draws))
    delta_perm = linalg.solve_triangular(L_perm.T, eps, lower=False)
    delta = np.empty_like(delta_perm)
    delta[perm, :] = delta_perm
    return mean[None, :] + delta.T
