"""
One point for the parameters: the posterior mode, or the maximum of the likelihood (MML).

theta is integrated out. Random effects, the parameters whose prior reads another parameter, get a normal distribution (Laplace), and
everything else is one point: `HyperLayer`, solved by `settle()`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import torch

from .engine import register_solver
from .solvers_cvb import HyperLayer, NormalLayer
from .solvers_vi import downhill, pack_fit_result, settle
from .sparse_hess import rcm_cholesky, sample_from_rcm_cholesky

if TYPE_CHECKING:
    from .engine import FitResult, GLLVAMPyTorchEngine


@register_solver("mml")
def solve_mml(
    eng: GLLVAMPyTorchEngine, max_iter: Optional[int] = None, draws: int = 1000, seed: int = 1, prior: bool = False,
    normal: Sequence[str] = (),
) -> FitResult:
    """Maximise the likelihood, with theta and the random effects integrated out, plus with `prior` the log priors of the rest as
    densities on their own scale. `log_evidence` is the log-likelihood there, without the priors. `normal`: more parameters that get
    a normal distribution, like random effects.
    """
    eng.check_nodes()
    t0 = time.perf_counter()
    eng = eng.one_point(normal)
    q, m = eng.q_u, eng.dim_h
    u, h = eng._smart_init()
    layer = HyperLayer(NormalLayer(eng, seed, "hessian"), u, "natural" if prior else "none")
    h, fit, H_h = settle(layer, h, max_iter or 500)
    while (other := eng.better_signs(layer.u, h)) is not None:
        layer = HyperLayer(NormalLayer(eng, seed, "hessian"), other[0], "natural" if prior else "none")
        h, fit, H_h = settle(layer, other[1], max_iter or 500)
    u, z = layer.u, layer.inside.z
    x, damping, sample = np.concatenate([u, h]), 0.0, None
    bound = np.zeros(m, dtype=bool)
    if H_h is not None:
        # A parameter that ran to its bound, such as a random-effect sd at 0: its unbounded value has no end and an sd of its own that
        # means nothing. The rest is judged without it
        limited = np.concatenate([
            h[a:b] < 0 if blk["bijector"] == "log" else np.full(b - a, blk["bijector"] == "interval") for blk, a, b, _ in eng.h_slices
        ] or [bound])
        bound = limited & (np.sqrt(np.diag(np.linalg.inv(H_h + 1e-12 * np.eye(m)))) > 5.0)
        if bound.any():
            rest = H_h[np.ix_(~bound, ~bound)]
            flat = len(rest) > 0 and np.linalg.eigvalsh(rest)[0] <= 1e-6
            fit["converged"] = bool(fit["distance_sd"] < 0.05 and downhill(H_h) is None and not flat)
        # h is normal around its point, and u normal around its mode for each h: together a normal with this precision
        P = np.zeros((q + m, q + m))
        P[q:, q:] = H_h
        if q > 0:
            H = eng.marginal(u, h).curvature(x)
            P[:q] = H[:q]
            P[q:, :q] = H[q:, :q]
            P[q:, q:] += H[q:, :q] @ np.linalg.solve(H[:q, :q], H[:q, q:])
        L, perm, _, damping = rcm_cholesky(P, return_info=True)
        sample = sample_from_rcm_cholesky(L, perm, x, max(2, int(draws)), np.random.default_rng(int(seed)))
    sample = np.repeat(x[None], 2, axis=0) if sample is None else sample
    at = [torch.tensor(v, dtype=torch.float64, device=eng.device) for v in (u, h)]
    log_prior = float(eng._unpack_env(*at, jacobian=False)[2]) if prior else 0.0
    unit_mean, unit_sd = eng._compute_unit_scores(u, h, z)
    res = pack_fit_result(
        eng, x, -fit["loss"] - log_prior, fit["converged"], draws_u=sample[:, :q], draws_h=sample[:, q:],
        unit_mean=unit_mean, unit_sd=unit_sd,
        diagnostics={
            "method": "mml", "prior": bool(prior), "device": str(eng.device), "seed": int(seed), "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0, "normal": [str(blk["var"]) for blk in eng.l2_blocks], "n_free": m,
            "damping_added": float(damping), "at_bound": sorted({str(blk["var"]) for blk, a, b, _ in eng.h_slices if bound[a:b].any()}), "shared_nodes": eng._shared.n_nodes if eng._shared is not None else None,
            **eng.node_quality(u, h, z),
            **{k: fit[k] for k in ("nit", "nfev", "max_iter_used", "hit_max_iter", "max_grad", "saddles_left", "min_curvature", "newton_decrease", "distance_sd") if k in fit},
        },
    )
    if H_h is None:
        res.estimate = eng._to_natural_batch(x[None, :q], x[None, q:])[0]
        return res
    res = eng.at_point(res, x, P + damping * np.eye(q + m))
    res.sd[(eng.natural_jacobian(x)[:, q:][:, bound] != 0).any(axis=1)] = np.nan
    return res
