"""
Marginal maximum likelihood: Layer 1 integrated out, (u, h) at one point, no priors on them.

It is `cvb` with another choice for u and h. The integral, its gradient (the E step) and the curvature (Louis) are those of the
engine; the outer search is the one of `iwvi(K = 1)`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
import torch

from .engine import register_solver
from .solvers_vi import pack_fit_result, settle
from .sparse_hess import rcm_cholesky, sample_from_rcm_cholesky

if TYPE_CHECKING:
    from .engine import FitResult, GLLVAMPyTorchEngine


@register_solver("mml")
def solve_mml(eng: GLLVAMPyTorchEngine, max_iter: Optional[int] = None, draws: int = 1000, seed: int = 1) -> FitResult:
    """Maximise sum_i log p(y_i | u, h). `log_evidence` is the maximised log-likelihood; the priors of u and h are left out."""
    if eng.h_in_l2_prior or eng.prior_factors:
        raise ValueError(
            "mml() leaves the priors of the parameters out, and in this model a parameter is known only through the prior of "
            "another one (a hierarchical prior). Use cvb(), which integrates it."
        )
    t0, q, m = time.perf_counter(), eng.q_u, eng.dim_h
    z: Any = None

    def prior(x: np.ndarray) -> Tuple[float, np.ndarray]:
        x_t = torch.tensor(x, dtype=torch.float64, device=eng.device, requires_grad=True)
        _, lp_u, lp_h = eng._unpack_env(x_t[:q], x_t[q:])
        lp = lp_u + lp_h
        return float(lp.detach()), torch.autograd.grad(lp, x_t, allow_unused=True, materialize_grads=True)[0].cpu().numpy()

    def fg(x: np.ndarray) -> Tuple[float, np.ndarray]:
        nonlocal z
        value, g_u, g_h, z = eng.eval_neg_log_post(x[:q], x[q:], z_cache=z)
        lp, g = prior(x)
        return value + lp, np.concatenate([g_u, g_h]) + g

    def curvature(x: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        core = eng.core_at(x[:q], x[q:])
        if core is not None:
            return core.curvature(x, prior=False), {}
        H = np.zeros((q + m, q + m))
        if q > 0:
            H[:q, :q] = eng._hessian_u(x[:q], x[q:], z) - eng._prior_hessian_u(x[:q], x[q:])
        for j in range(q, q + m):
            e = 1e-4 * (np.arange(q + m) == j)
            H[j] = H[:, j] = (fg(x + e)[1] - fg(x - e)[1]) / 2e-4
        return 0.5 * (H + H.T), {}

    x, fit, H = settle(fg, np.concatenate(eng._smart_init()), max_iter or 500, curvature, lambda x: eng.refine_nodes(x[:q], x[q:]))
    damping, sample = 0.0, np.repeat(x[None], 2, axis=0)
    if H is not None:
        L, perm, _, damping = rcm_cholesky(H[0], return_info=True)
        sample = sample_from_rcm_cholesky(L, perm, x, max(2, int(draws)), np.random.default_rng(int(seed)))
    unit_mean, unit_sd = eng._compute_unit_scores(x[:q], x[q:], z)
    res = pack_fit_result(
        eng, x, -fit["loss"], fit["converged"], draws_u=sample[:, :q], draws_h=sample[:, q:],
        unit_mean=unit_mean, unit_sd=unit_sd,
        diagnostics={
            "method": "mml", "device": str(eng.device), "seed": int(seed), "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0, "q_u": q, "dim_h": m, "n_free": q + m, "damping_added": float(damping),
            "shared_nodes": eng._shared.n_nodes if eng._shared is not None else None,
            **{k: fit[k] for k in ("nit", "nfev", "max_iter_used", "hit_max_iter", "max_grad", "saddles_left", "min_curvature", "newton_decrease") if k in fit},
        },
    )
    # The estimates are the maximum, and their covariance comes from it by the delta method, not from the draws
    natural = lambda x: eng._to_natural_batch(x[:, :q], x[:, q:])
    res.estimate = natural(x[None])[0]
    if H is not None:
        eps = 1e-5 * np.eye(q + m)
        J = (natural(x + eps) - natural(x - eps)).T / 2e-5
        res.vcov = J @ np.linalg.solve(H[0] + damping * np.eye(q + m), J.T)
        res.sd = np.sqrt(np.maximum(np.diag(res.vcov), 0.0))
    return res
