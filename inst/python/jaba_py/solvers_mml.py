"""
One point for the parameters: Layer 1 integrated out, (u, h) at the posterior mode, or at the maximum of the likelihood (MML).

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
def solve_mml(
    eng: GLLVAMPyTorchEngine, max_iter: Optional[int] = None, draws: int = 1000, seed: int = 1, prior: bool = False,
) -> FitResult:
    """Maximise sum_i log p(y_i | u, h), plus with `prior` the log priors of u and h as densities on their own scale.

    `log_evidence` is the log-likelihood there, without the priors.
    """
    if eng.h_in_l2_prior or eng.prior_factors:
        raise ValueError(
            "One point for the parameters does not work here: a parameter is known only through the prior of another one "
            "(a hierarchical prior), and the two together have no maximum. Use parameters = \"normal\", which integrates it."
        )
    t0, q, m = time.perf_counter(), eng.q_u, eng.dim_h
    z: Any = None

    def without(x_t: torch.Tensor) -> torch.Tensor:
        """The engine has the priors on the free scale. This is what the objective has less than that."""
        lp = sum(eng._unpack_env(x_t[:q], x_t[q:])[1:])
        return lp - sum(eng._unpack_env(x_t[:q], x_t[q:], jacobian=False)[1:]) if prior else lp

    def fg(x: np.ndarray) -> Tuple[float, np.ndarray]:
        nonlocal z
        value, g_u, g_h, z = eng.eval_neg_log_post(x[:q], x[q:], z_cache=z)
        x_t = torch.tensor(x, dtype=torch.float64, device=eng.device, requires_grad=True)
        less = without(x_t)
        g = torch.autograd.grad(less, x_t, allow_unused=True, materialize_grads=True)[0].cpu().numpy() if less.requires_grad else 0.0
        return value + float(less.detach()), np.concatenate([g_u, g_h]) + g

    def curvature(x: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        core = eng.core_at(x[:q], x[q:])
        if core is not None:
            H = core.curvature(x, prior=False)
        else:
            H = np.zeros((q + m, q + m))
            if q > 0:
                H[:q, :q] = eng._hessian_u(x[:q], x[q:], z) - eng._prior_hessian_u(x[:q], x[q:])
            likelihood = lambda x: np.concatenate(eng.eval_neg_log_post(x[:q], x[q:], z_cache=z)[1:3]) + prior_gradient(x)
            for j in range(q, q + m):
                e = 1e-4 * (np.arange(q + m) == j)
                H[j] = H[:, j] = (likelihood(x + e) - likelihood(x - e)) / 2e-4
        if prior:
            x_t = torch.tensor(x, dtype=torch.float64, device=eng.device)
            H = H - torch.func.hessian(lambda x: sum(eng._unpack_env(x[:q], x[q:], jacobian=False)[1:]))(x_t).cpu().numpy()
        return 0.5 * (H + H.T), {}

    def prior_gradient(x: np.ndarray) -> np.ndarray:
        x_t = torch.tensor(x, dtype=torch.float64, device=eng.device)
        return torch.func.grad(lambda x: sum(eng._unpack_env(x[:q], x[q:])[1:]))(x_t).cpu().numpy()

    x, fit, H = settle(fg, np.concatenate(eng._smart_init()), max_iter or 500, curvature, lambda x: eng.refine_nodes(x[:q], x[q:]))
    damping, sample = 0.0, np.repeat(x[None], 2, axis=0)
    if H is not None:
        L, perm, _, damping = rcm_cholesky(H[0], return_info=True)
        sample = sample_from_rcm_cholesky(L, perm, x, max(2, int(draws)), np.random.default_rng(int(seed)))
    unit_mean, unit_sd = eng._compute_unit_scores(x[:q], x[q:], z)
    log_prior = float(sum(eng._unpack_env(*(torch.tensor(v, device=eng.device) for v in (x[:q], x[q:])), jacobian=False)[1:])) if prior else 0.0
    res = pack_fit_result(
        eng, x, -fit["loss"] - log_prior, fit["converged"], draws_u=sample[:, :q], draws_h=sample[:, q:],
        unit_mean=unit_mean, unit_sd=unit_sd,
        diagnostics={
            "method": "mml", "prior": bool(prior), "device": str(eng.device), "seed": int(seed), "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0, "q_u": q, "dim_h": m, "n_free": q + m, "damping_added": float(damping),
            "shared_nodes": eng._shared.n_nodes if eng._shared is not None else None,
            **{k: fit[k] for k in ("nit", "nfev", "max_iter_used", "hit_max_iter", "max_grad", "saddles_left", "min_curvature", "newton_decrease", "distance_sd") if k in fit},
        },
    )
    # The estimates are the maximum, and their covariance comes from it by the delta method, not from the draws
    natural = lambda x: eng._to_natural_batch(x[:, :q], x[:, q:])
    res.estimate = natural(x[None])[0]
    if H is not None:
        J = eng.natural_jacobian(x)
        res.vcov = J @ np.linalg.solve(H[0] + damping * np.eye(q + m), J.T)
        res.sd = np.sqrt(np.maximum(np.diag(res.vcov), 0.0))
    return res
