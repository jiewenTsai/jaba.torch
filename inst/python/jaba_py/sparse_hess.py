"""
Sparse Hessian coloring (Curtis-Powell-Reid Distance-2), automatic PyTorch sparsity
probing, and single-pass Reverse Cuthill-McKee Cholesky factorization + sampling.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy import linalg, sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee


def grad_rows(out: Optional[torch.Tensor], inputs: Any, seeds: torch.Tensor, size: int = 1) -> Any:
    """`seeds[m]` times d out / d inputs for every m, by batched backward passes of torch.autograd.

    `size` is the number of elements in the graph; it limits how many rows go into one pass, and so the memory.
    """
    one = isinstance(inputs, torch.Tensor)
    xs = (inputs,) if one else tuple(inputs)
    grads: List[Any] = []
    if out is not None and out.requires_grad and len(seeds) > 0:
        step = max(1, int(4_000_000 // max(1, size)))
        grads = [
            torch.autograd.grad(out, xs, sd, retain_graph=True, allow_unused=True, is_grads_batched=True)
            for sd in seeds.split(step)
        ]
    rows = [
        torch.cat([g[k] for g in grads]).detach() if grads and grads[0][k] is not None else x.new_zeros((len(seeds), *x.shape))
        for k, x in enumerate(xs)
    ]
    return rows[0] if one else rows


def unit_hessian(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """[N, r, r] second derivatives for a gradient g [N, r] at x [N, r] whose units do not share anything."""
    r = x.shape[1]
    seeds = torch.eye(r, dtype=torch.float64, device=x.device).unsqueeze(1).expand(r, x.shape[0], r)
    return grad_rows(g, x, seeds).permute(1, 2, 0)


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


def star_coloring(link: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Groups of columns of a symmetric matrix that one product each recovers, and the mask of its hubs.

    A hub is linked to many columns (a regression weight). It gets a group of its own, and its row is read from its
    column, so it does not keep the other columns apart.
    """
    q = len(link)
    link = link | np.eye(q, dtype=bool)
    hub = link.sum(axis=1) > max(8.0, 2.0 * np.sqrt(q))
    free = np.where(~hub)[0]
    rows, cols = np.nonzero(link[np.ix_(free, free)])
    return [np.array([j]) for j in np.where(hub)[0]] + [free[g] for g in greedy_distance2_coloring(len(free), rows, cols)], hub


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


class BandedCholeskyFactor:
    """Memory-efficient O(q * bw) lower-banded Cholesky factor for sparse RCM matrices."""

    def __init__(self, cb: np.ndarray, bw: int, q: int):
        self.cb = cb  # SciPy lower-banded shape (bw + 1, q): cb[i - j, j] = L[i, j]
        self.bw = int(bw)
        self.q = int(q)
        self.shape = (self.q, self.q)
        self.dtype = np.float64

    def to_dense(self) -> np.ndarray:
        L = np.zeros((self.q, self.q), dtype=np.float64)
        for k in range(self.bw + 1):
            if k == 0:
                np.fill_diagonal(L, self.cb[0])
            else:
                idx = np.arange(self.q - k)
                L[idx + k, idx] = self.cb[k, : self.q - k]
        return L

    def __array__(self, dtype=None):
        arr = self.to_dense()
        return arr if dtype is None else arr.astype(dtype)


def _pack_lower_banded(Hp: np.ndarray, bw: int) -> np.ndarray:
    q = Hp.shape[0]
    ab = np.zeros((bw + 1, q), dtype=np.float64)
    for k in range(bw + 1):
        if k == 0:
            ab[0, :] = np.diag(Hp)
        else:
            idx = np.arange(q - k)
            ab[k, : q - k] = Hp[idx + k, idx]
    return ab


def rcm_cholesky(
    H: Any,
    min_eig: float = 1e-6,
    return_info: bool = False,
) -> Union[Tuple[Any, np.ndarray, float], Tuple[Any, np.ndarray, float, float]]:
    """
    Single-pass Reverse Cuthill-McKee permutation + Cholesky of H[perm, perm].
    Accepts either a dense `np.ndarray` or a `scipy.sparse.spmatrix`.
    Uses O(q * bw^2) SciPy banded Cholesky directly from sparse CSC (zero dense
    q x q allocation!) when H is sparse (or dense with q > 128) and bw <= q // 3,
    falling back to dense Cholesky / eigenvalue clamping otherwise.
    """
    q = int(H.shape[0])
    if q == 0:
        if return_info:
            return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), 0.0, 0.0
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), 0.0

    is_sp = sparse.issparse(H)
    if is_sp:
        H_sym_sp = (0.5 * (H + H.T)).tocsc()
        H_sym_sp.eliminate_zeros()
        perm = reverse_cuthill_mckee(H_sym_sp, symmetric_mode=True).astype(np.int64)
        Hp_sp = H_sym_sp[perm, :][:, perm].tocsc()
        Hp_lo = sparse.tril(Hp_sp, format="coo")
        bw = int(np.max(Hp_lo.row - Hp_lo.col)) if Hp_lo.nnz > 0 else 0
        if 0 <= bw <= max(64, q // 3):
            ab0 = np.zeros((bw + 1, q), dtype=np.float64)
            if Hp_lo.nnz > 0:
                ab0[Hp_lo.row - Hp_lo.col, Hp_lo.col] = Hp_lo.data
            jitter = 0.0
            max_jitter = max(float(min_eig) * 1e3, 1e-3)
            for _ in range(5):
                if jitter > max_jitter:
                    break
                try:
                    ab = ab0 if jitter == 0.0 else ab0.copy()
                    if jitter > 0.0:
                        ab[0, :] += jitter
                    cb = linalg.cholesky_banded(ab, lower=True)
                    logdet = 2.0 * float(np.sum(np.log(cb[0, :])))
                    fac = BandedCholeskyFactor(cb, bw, q)
                    if return_info:
                        return fac, perm, logdet, float(jitter)
                    return fac, perm, logdet
                except linalg.LinAlgError:
                    jitter = min_eig if jitter == 0.0 else jitter * 10.0
        Hp = Hp_sp.toarray()
    else:
        H_sym = 0.5 * (H + H.T)
        nz = sparse.csr_matrix(np.abs(H_sym) > 1e-12)
        perm = reverse_cuthill_mckee(nz, symmetric_mode=True).astype(np.int64)
        Hp = H_sym[np.ix_(perm, perm)]

        # Fast banded Cholesky path for large sparse psychometric Hessians (e.g. J >= 100 items)
        if q > 128:
            nz_p = sparse.coo_matrix(np.abs(Hp) > 1e-12)
            bw = int(np.max(nz_p.row - nz_p.col)) if nz_p.nnz > 0 else 0
            if 0 <= bw <= q // 3:
                ab0 = _pack_lower_banded(Hp, bw)
                jitter = 0.0
                max_jitter = max(float(min_eig) * 1e3, 1e-3)
                for _ in range(5):
                    if jitter > max_jitter:
                        break
                    try:
                        ab = ab0 if jitter == 0.0 else ab0.copy()
                        if jitter > 0.0:
                            ab[0, :] += jitter
                        cb = linalg.cholesky_banded(ab, lower=True)
                        logdet = 2.0 * float(np.sum(np.log(cb[0, :])))
                        fac = BandedCholeskyFactor(cb, bw, q)
                        if return_info:
                            return fac, perm, logdet, float(jitter)
                        return fac, perm, logdet
                    except linalg.LinAlgError:
                        jitter = min_eig if jitter == 0.0 else jitter * 10.0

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
    min_eig = max(float(min_eig), 1e-12 * float(evals[-1]))  # smaller ones are rounding error
    damping = float(max(0.0, float(min_eig) - float(evals[0])))
    evals_clamped = np.maximum(evals, min_eig)
    Hp_pd = (evecs * evals_clamped[None, :]) @ evecs.T
    L_perm = linalg.cholesky(0.5 * (Hp_pd + Hp_pd.T), lower=True)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L_perm))))
    if return_info:
        return L_perm, perm, logdet, damping
    return L_perm, perm, logdet


def sample_from_rcm_cholesky(
    L_perm: Any,
    perm: np.ndarray,
    mean: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw [n_draws, q] from N(mean, H^{-1}) directly via triangular or banded solve."""
    q = len(mean)
    if q == 0:
        return np.zeros((n_draws, 0), dtype=np.float64)
    return mean[None, :] + unwhiten(L_perm, perm, rng.standard_normal((q, n_draws))).T


def unwhiten(L_perm: Any, perm: np.ndarray, x: np.ndarray) -> np.ndarray:
    """u = H^{-1/2} x (a vector, or one column each), so u'Hu = x'x and a standard normal x gives u ~ N(0, H^{-1})."""
    if isinstance(L_perm, BandedCholeskyFactor):
        bw, q = L_perm.bw, L_perm.q
        ub = np.zeros((bw + 1, q), dtype=np.float64)
        for k in range(bw + 1):
            ub[bw - k, k:] = L_perm.cb[k, : q - k]
        v = linalg.solve_banded((0, bw), ub, x)
    else:
        v = linalg.solve_triangular(L_perm.T, x, lower=False)
    u = np.empty_like(v)
    u[perm] = v
    return u


def half_logdet(L_perm: Any) -> float:
    """log|H| / 2 from the dense or banded Cholesky factor of H."""
    return float(np.sum(np.log(L_perm.cb[0] if isinstance(L_perm, BandedCholeskyFactor) else np.diag(L_perm))))


def whiten_gradient(L_perm: Any, perm: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Gradient with respect to the x of `unwhiten()`."""
    if isinstance(L_perm, BandedCholeskyFactor):
        return linalg.solve_banded((L_perm.bw, 0), L_perm.cb, g[perm])
    return linalg.solve_triangular(L_perm, g[perm], lower=True)


def solve_from_rcm_cholesky(L_perm: Any, perm: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """H^{-1} rhs from the dense or banded RCM Cholesky factor of H."""
    out = np.empty(len(rhs), dtype=np.float64)
    if isinstance(L_perm, BandedCholeskyFactor):
        out[perm] = linalg.cho_solve_banded((L_perm.cb, True), rhs[perm])
    else:
        out[perm] = linalg.cho_solve((L_perm, True), rhs[perm])
    return out


def quad_form_from_rcm_cholesky(
    L_perm: Any,
    perm: np.ndarray,
    J_2d: np.ndarray,
) -> np.ndarray:
    """
    Compute epistemic predictive variances `v_k = J_k H^{-1} J_k^T = ||L^{-1} P J_k^T||_2^2`
    directly from a dense or banded RCM Cholesky factor (zero dense q x q inversion).
    """
    J_arr = np.asarray(J_2d, dtype=np.float64)
    if J_arr.ndim != 2:
        raise ValueError(f"J_2d must be 2D [M, q], got shape {J_arr.shape}.")
    M, q = J_arr.shape
    if M == 0 or q == 0:
        return np.zeros(M, dtype=np.float64)
    rhs = np.ascontiguousarray(J_arr[:, perm].T)  # [q, M]
    if isinstance(L_perm, BandedCholeskyFactor):
        sol = linalg.solve_banded((L_perm.bw, 0), L_perm.cb, rhs)
    else:
        sol = linalg.solve_triangular(L_perm, rhs, lower=True)
    return np.sum(sol * sol, axis=0)


def louis_auto_gamma(
    H_comp: np.ndarray,
    I_miss: np.ndarray,
    H_prior: np.ndarray,
) -> Tuple[float, float, str]:
    """
    Shared Louis (1982) missing-information attenuation solver:
    gamma* = min(1, (1 - 1e-6) / lambda_max(A^{-1/2} I_miss A^{-1/2})) with A = H_comp,
    or A = H_comp + H_prior when H_comp is (near) singular.
    Returns (gamma, lambda_max, whitening_basis).
    """
    A = 0.5 * (H_comp + H_comp.T)
    whiten = "H_comp"
    ev = np.linalg.eigvalsh(A)
    if ev.size == 0:
        return 1.0, 0.0, whiten
    if ev[0] <= 1e-8 * max(float(ev[-1]), 1e-300):
        A = 0.5 * ((H_comp + H_prior) + (H_comp + H_prior).T)
        whiten = "H_comp+H_prior"
    evA, VA = np.linalg.eigh(A)
    evA = np.maximum(evA, 1e-12 * max(float(evA[-1]), 1e-300))
    Wh = VA / np.sqrt(evA)[None, :]
    M = Wh.T @ I_miss @ Wh
    lam = float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
    gamma = 1.0 if lam <= 0.0 else float(min(1.0, (1.0 - 1e-6) / lam))
    return gamma, lam, whiten
