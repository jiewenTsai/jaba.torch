"""
Hessians: groups of columns that one product recovers, and the Cholesky factor of a precision with its solves and draws.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from scipy import linalg, sparse

Coloring = Tuple[np.ndarray, np.ndarray, List[np.ndarray]]  # rows and columns of the nonzero entries, groups of columns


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


def distance2_coloring(link: np.ndarray) -> Coloring:
    """Groups of columns of a symmetric sparse matrix that one product recovers (Curtis, Powell and Reid).

    `link` [q, q] says where the matrix can be nonzero. Two columns share a group when no row reads both.
    Returns the positions (rows, cols) of the nonzero entries and the groups.
    """
    q = len(link)
    link = link | link.T | np.eye(q, dtype=bool)
    near = link.astype(np.float32)
    near = near @ near > 0
    color = np.full(q, -1, dtype=np.int64)
    for v in np.argsort(-link.sum(axis=1), kind="stable"):
        taken = np.zeros(q + 1, dtype=bool)
        taken[color[near[v]]] = True  # -1, no color yet, falls on the last place
        color[v] = np.argmin(taken[:q])
    return (*np.nonzero(link), [np.where(color == c)[0] for c in range(color.max(initial=-1) + 1)])


def star_coloring(link: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """The groups of `distance2_coloring()`, and the mask of the hubs.

    A hub is linked to many columns (a regression weight). It gets a group of its own, and its row is read from its
    column, so it does not keep the other columns apart.
    """
    q = len(link)
    hub = (link | np.eye(q, dtype=bool)).sum(axis=1) > max(8.0, 2.0 * np.sqrt(q))
    free = np.where(~hub)[0]
    return [np.array([j]) for j in np.where(hub)[0]] + [free[g] for g in distance2_coloring(link[np.ix_(free, free)])[2]], hub


def group_seeds(q: int, groups: List[np.ndarray]) -> np.ndarray:
    """[number of groups, q]: one row for each group, 1 at its columns."""
    seeds = np.zeros((len(groups), q))
    for c, grp in enumerate(groups):
        seeds[c, grp] = 1.0
    return seeds


def from_groups(coloring: Coloring, products: np.ndarray) -> sparse.csc_matrix:
    """The symmetric matrix from its products [q, number of groups] with `group_seeds()`."""
    rows, cols, groups = coloring
    q = len(products)
    color = np.zeros(q, dtype=np.int64)
    for c, grp in enumerate(groups):
        color[grp] = c
    H = sparse.csc_matrix((products[rows, color[cols]], (rows, cols)), shape=(q, q))
    return 0.5 * (H + H.T)


def cholesky(H: np.ndarray, min_eig: float = 1e-6) -> Tuple[np.ndarray, float, float]:
    """(L, log|H|, damping) with H = L L'. An H that is not positive gets its eigenvalues raised to `min_eig`; damping > 0 says so."""
    H = 0.5 * (H + H.T)
    try:
        L, damping = linalg.cholesky(H, lower=True), 0.0
    except linalg.LinAlgError:
        values, vectors = linalg.eigh(H)
        least = max(min_eig, 1e-12 * float(values[-1]))  # smaller ones are rounding error
        L, damping = linalg.cholesky((vectors * np.maximum(values, least)) @ vectors.T, lower=True), max(0.0, least - float(values[0]))
    return L, 2.0 * float(np.sum(np.log(np.diag(L)))), float(damping)


def unwhiten(L: np.ndarray, x: np.ndarray) -> np.ndarray:
    """u = H^-1/2 x (a vector, or one column each): a standard normal x gives u ~ N(0, H^-1)."""
    return linalg.solve_triangular(L, x, lower=True, trans="T")


def whiten_gradient(L: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Gradient with respect to the x of `unwhiten()`."""
    return linalg.solve_triangular(L, g, lower=True)


def normal_draws(L: np.ndarray, mean: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """[n, q] draws from N(mean, H^-1)."""
    return mean + unwhiten(L, rng.standard_normal((len(mean), n))).T
