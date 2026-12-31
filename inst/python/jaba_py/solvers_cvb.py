"""
cvb(): theta is integrated out exactly, u gets a normal distribution, h is integrated on nodes.

Two parts that know nothing of each other:
  - `NormalLayer`, the optimizer: for one h it returns the centre and the curvature of u.
  - `grid_nodes()` and `t_nodes()`, the integrators: they return nodes h and their log weights.
`solve_cvb()` finds where p(h | y) lies, evaluates the optimizer at every node, and draws from the mixture.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import linalg, optimize, stats

from .engine import FitResult, GLLVAMPyTorchEngine, register_solver
from .ops import _LOG_2PI, _lagrange_weights, finite_diff_hessian, gh_grid_nd, psis_smooth_log_weights
from .solvers_vi import _distance, pack_fit_result
from .sparse_hess import (
    BandedCholeskyFactor,
    half_logdet,
    rcm_cholesky,
    sample_from_rcm_cholesky,
    solve_from_rcm_cholesky,
    unwhiten,
    whiten_gradient,
)

Factor = Tuple[Any, np.ndarray]  # Cholesky factor of a curvature, and its permutation


@dataclass
class Peak:
    """The mode of u for one h: the factor of the curvature there and log p(y, h) by Laplace's method."""

    h: np.ndarray
    u: np.ndarray
    factor: Factor
    log_prob: float
    z: Any  # the centres of the Layer 1 quadrature
    ok: bool


class NormalLayer:
    """A normal distribution of u for a given h. It remembers the last curvature and centres as a warm start."""

    def __init__(self, eng: GLLVAMPyTorchEngine, seed: int, curvature: str, **curvature_args: Any) -> None:
        self.eng, self.seed = eng, int(seed)
        self.curvature = curvature
        self.curvature_args = curvature_args
        self.factor: Optional[Factor] = None
        self.z: Any = None
        if eng.d_theta > 0:
            zero = lambda: torch.zeros((eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device)  # noqa: E731
            self.z = [zero() for _ in range(eng.C_classes)] if eng.C_classes > 1 else zero()
        name = str(curvature).lower()
        self.meta: Dict[str, Any] = {
            "curvature_requested": name,
            "curvature_used": ("louis_ggn" if eng._has_neural_ops else "hessian") if name == "auto" else name,
            "damping_added": 0.0,
            "fallback_to_fisher_mc": False,
        }

    def factor_at(self, u: np.ndarray, h: np.ndarray, z: Any, curvature: Optional[str] = None) -> Tuple[Factor, float, Dict[str, Any]]:
        """(factor of the curvature at u, its log determinant, how it was computed)."""
        H, meta = self.eng._curvature_u(u, h, z_cache=z, curvature=curvature or self.curvature, seed=self.seed, **self.curvature_args)
        ready = meta.pop("_pre_factor", None)
        if ready is not None:
            return (ready[0], ready[1]), ready[2], meta
        L, perm, logdet, meta["damping_added"] = rcm_cholesky(H, return_info=True)
        meta["banded_cholesky"] = isinstance(L, BandedCholeskyFactor)
        return (L, perm), logdet, meta

    def mode(self, h: np.ndarray, start: np.ndarray, max_iter: int, curvature: Optional[str] = None) -> Peak:
        eng = self.eng
        if eng.q_u == 0:
            value, _, _, self.z = eng.eval_neg_log_post(np.zeros(0), h, z_cache=self.z, need_grad=False)
            return Peak(h, np.zeros(0), (np.zeros((0, 0)), np.zeros(0, dtype=np.int64)), -value, self.z, True)

        # Search in the coordinates x of u = start + H^-1/2 x, with the latest curvature H: there the loss is close to round
        factor = self.factor
        to_u = (lambda x: start + x) if factor is None else (lambda x: start + unwhiten(*factor, x))

        def loss(x: np.ndarray) -> Tuple[float, np.ndarray]:
            value, g, _, self.z = eng.eval_neg_log_post(to_u(x), h, z_cache=self.z, need_grad=True)
            return value, g if factor is None else whiten_gradient(*factor, g)

        # Near the mode of the last h a full step x - g is Newton's, and the gradient is the distance to the mode in posterior sds
        x, (value, g) = np.zeros(eng.q_u), loss(np.zeros(eng.q_u))
        ok = False
        while factor is not None and not ok:
            new_value, new_g = loss(x - g)
            if not np.linalg.norm(new_g) < 0.5 * np.linalg.norm(g):
                break
            x, value, g = x - g, new_value, new_g
            ok = bool(np.linalg.norm(g) < 1e-6)
        if not ok:
            res = optimize.minimize(loss, x, method="L-BFGS-B", jac=True, options={"ftol": 1e-15, "gtol": 1e-6, "maxiter": max_iter})
            x, value, ok = res.x, float(res.fun), bool(res.success)
        u, z = to_u(x), self.z
        if eng.refine_nodes(u, h):
            return self.mode(h, u, max_iter, curvature)
        new, logdet, meta = self.factor_at(u, h, z, curvature)
        if meta["damping_added"] == 0.0:
            self.factor = new
        if curvature is None:
            self.meta = meta
        ok = ok and meta["damping_added"] <= 1e-3  # a mode has positive curvature
        return Peak(h, u, new, -float(value) + 0.5 * eng.q_u * _LOG_2PI - 0.5 * logdet, z, ok)

    def _pairs(self, factor: Factor) -> np.ndarray:
        eps = sample_from_rcm_cholesky(*factor, np.zeros(self.eng.q_u), 32, np.random.default_rng(self.seed))
        return np.vstack([eps, -eps])

    def mean_shift(self, peak: Peak) -> Tuple[np.ndarray, float]:
        """Shift from the mode to the mean m of the Gaussian q(u) = N(m, H^-1) that solves E_q[grad] = 0.

        Two steps of m <- m - H^-1 E_q[grad] (Khan & Rue, 2023, eq. 12, with H held), antithetic draws.
        No shift when the second step is not shorter: then the steps do not converge (a weakly identified model).
        Also returns E_q[loss] at the mode, for the test in `mean()`.
        """
        shift = np.zeros(self.eng.q_u)
        if self.eng.q_u == 0 or self.meta["curvature_used"] != "hessian" or self.meta["damping_added"] > 0.0:
            return shift, 0.0
        length, loss_mode = np.inf, None
        draws = self._pairs(peak.factor)
        for _ in range(2):
            ev = [self.eng.eval_neg_log_post(peak.u + shift + e, peak.h, z_cache=peak.z, newton_steps=3) for e in draws]
            loss_mode = float(np.mean([v[0] for v in ev])) if loss_mode is None else loss_mode
            g = np.mean([v[1] for v in ev], axis=0)
            step = solve_from_rcm_cholesky(*peak.factor, g)
            if not step @ g < length:
                return np.zeros(self.eng.q_u), loss_mode
            length = step @ g
            shift = shift - step
        return shift, loss_mode

    def mean(self, peak: Peak, shift: np.ndarray, loss_mode: Optional[float] = None) -> Tuple[np.ndarray, Factor]:
        """(mean, factor of the curvature there). The mode stays when the curvature at the mean is not positive or, with
        `loss_mode`, when the variational bound -E_q[loss] - log|H| / 2 is not higher at the mean."""
        if shift.any():
            u = peak.u + shift
            factor, _, meta = self.factor_at(u, peak.h, peak.z)
            better = meta["damping_added"] == 0.0
            if better and loss_mode is not None:
                loss = np.mean([
                    self.eng.eval_neg_log_post(u + e, peak.h, z_cache=peak.z, need_grad=False, newton_steps=3)[0] for e in self._pairs(factor)
                ])
                better = loss + half_logdet(factor[0]) < loss_mode + half_logdet(peak.factor[0])
            if better:
                return u, factor
        return peak.u, peak.factor


# --- Integrators over h: nodes in the coordinates of p(h | y), centre h_hat and spread S ---

def grid_nodes(dim: int, points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Product Gauss-Hermite nodes z, and log weights for a density of z."""
    z, log_w = gh_grid_nd(dim, points)
    return z, log_w + 0.5 * np.sum(z ** 2, axis=1) + 0.5 * dim * _LOG_2PI


def t_nodes(dim: int, n: int, width: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Mirrored Sobol points of a product of split t(5) distributions, `width[0]` above and `width[1]` below 0."""
    df = 5.0
    unif = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed).draw(max(32, n // 2), dtype=torch.float64).numpy()
    half = stats.t.ppf(np.clip(unif, 1e-9, 1.0 - 1e-9), df)
    t = np.vstack([half, -half])
    w = np.where(t > 0.0, width[0], width[1])
    return t * w, -(stats.t.logpdf(t, df) - np.log(w)).sum(axis=1)


def integrate_h(
    evaluate: Callable[[np.ndarray, int], Tuple[float, np.ndarray, Factor, bool]],
    h_hat: np.ndarray, H_h: np.ndarray, log_prob_hat: float,
    method: str, n_points: int, outer_draws: int, k_stop: float, draws: int, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Draws of (u, h) and log p(y). `evaluate(h, max_iter)` gives (log p(y, h), mean of u, factor, ok).

    "aghq" is the grid (default for at most 3 dimensions), "psis" the t nodes with Pareto smoothed weights.
    """
    dim = len(h_hat)
    values, vectors = np.linalg.eigh(0.5 * (H_h + H_h.T))
    V = np.linalg.inv(vectors @ np.diag(np.maximum(values, 0.25)) @ vectors.T)
    S = linalg.cholesky(0.5 * (V + V.T), lower=True)
    log_det_S = float(np.sum(np.log(np.diag(S))))
    method = method if method != "auto" else ("aghq" if dim <= 3 else "psis")
    grid = method == "aghq"

    if grid:
        z, log_w = grid_nodes(dim, int(n_points))
    else:
        # A width per side from the drop at 4 sds: a log sd whose prior sd may be zero has a long left tail only
        width = np.ones((2, dim))
        for k in range(dim):
            for side, sign in enumerate((1.0, -1.0)):
                drop = log_prob_hat - evaluate(h_hat + 4.0 * sign * S[:, k], 100)[0]
                width[side, k] = np.clip(4.0 / math.sqrt(2.0 * max(drop, 1e-9)), 1.0, 3.0) if np.isfinite(drop) else 1.0
        z, log_w = t_nodes(dim, int(outer_draws), width, int(rng.integers(2**31)))

    nodes = h_hat[None, :] + z @ S.T
    found = [evaluate(h, 120 if grid else 100) for h in nodes]
    log_prob = np.array([f[0] for f in found])
    u = np.array([f[1] for f in found]).reshape(len(found), -1)
    info: Dict[str, Any] = {"outer_method": method, "outer_nodes": len(found), "pareto_k_h": None, "inner_failures": sum(not f[3] for f in found)}

    if grid:
        total = log_prob + log_det_S + log_w
        log_ev = float(total.max() + np.log(np.sum(np.exp(total - total.max()))))
        # p(h | y) = N(z; 0, I) exp(r(z)): the rule already evaluated r at its nodes, so
        # draw z from the normal and reweight by the interpolated r (nodes are not draws).
        r = log_prob + 0.5 * np.sum(z ** 2, axis=1) + 0.5 * dim * _LOG_2PI
        z_all = rng.standard_normal((20 * draws, dim))
        r_all = np.clip(_lagrange_weights(z_all, int(n_points)) @ r, r.min(), r.max())
        p = np.exp(r_all - r_all.max())
        z_s = z_all[rng.choice(len(z_all), size=draws, replace=True, p=p / p.sum())]
        draws_h = h_hat[None, :] + z_s @ S.T
        centre = _lagrange_weights(z_s, int(n_points)) @ u
        nearest = np.argmin(((z_s[:, None, :] - z[None, :, :]) ** 2).sum(axis=2), axis=1)
    else:
        weights, k_hat, log_ev = psis_smooth_log_weights(log_prob + log_w + log_det_S)
        info["pareto_k_h"] = k_hat
        if k_hat is not None and k_hat > float(k_stop):
            raise RuntimeError(f"PSIS Pareto k_hat = {k_hat:.3f} exceeds hard stop k_stop = {k_stop:.2f}. Use jaba.rcpp::gibbs().")
        nearest = rng.choice(len(nodes), size=draws, replace=True, p=weights)
        draws_h, centre = nodes[nearest], u[nearest]

    draws_u = np.zeros((draws, u.shape[1]))
    for m in np.unique(nearest):
        rows = np.where(nearest == m)[0]
        draws_u[rows] = centre[rows] + sample_from_rcm_cholesky(*found[m][2], np.zeros(u.shape[1]), len(rows), rng)
    return draws_u, draws_h, float(log_ev), info


# --- Where p(h | y) lies ---

def _find_h(layer: NormalLayer, u: np.ndarray, h: np.ndarray, curvature: Optional[str]) -> Tuple[Peak, np.ndarray, bool]:
    """(the peak at the mode of h, the curvature of -log p(h | y) there, converged)."""
    eng = layer.eng
    last = max(180, 3 * eng.q_u)
    if eng.q_u > 0 and eng.core_at(u, h) is not None:
        # The core differentiates -log p(h | y), log determinant and moving modes included
        at = {"u": u.copy()}

        def exact(h_vec: np.ndarray) -> Tuple[float, np.ndarray]:
            p = layer.mode(h_vec, at["u"], max(120, 2 * eng.q_u), curvature)
            core = eng.core_at(p.u, h_vec) if np.isfinite(p.u).all() else None
            if core is None:
                return np.inf, np.zeros_like(h_vec)
            at["u"] = p.u
            return -p.log_prob, core.profile(np.concatenate([p.u, h_vec]))

        res = optimize.minimize(exact, h, method="BFGS", jac=True, options={"gtol": 5e-3, "maxiter": 25})
        peak = layer.mode(res.x, at["u"], last, curvature)
        H_h = eng.core_at(peak.u, peak.h).profile(np.concatenate([peak.u, peak.h]), hessian=True)
        H_h[np.diag_indices_from(H_h)] = np.maximum(np.diag(H_h), 0.25)
    elif eng.n_colors > 24 and eng.q_u > 0 and eng.d_theta > 0 and not eng.h_in_l2_prior:
        # Many colors make every curvature of u expensive: search over (u, h) together and profile u for the curvature of h
        def joint(x: np.ndarray) -> Tuple[float, np.ndarray]:
            value, g_u, g_h, layer.z = eng.eval_neg_log_post(x[: eng.q_u], x[eng.q_u :], z_cache=layer.z, need_grad=True)
            return value, np.concatenate([g_u, g_h])

        res = optimize.minimize(
            joint, np.concatenate([u, h]), method="L-BFGS-B", jac=True, options={"ftol": 1e-9, "gtol": 1e-4, "maxiter": max(150, 2 * eng.q_u)},
        )
        peak = layer.mode(res.x[eng.q_u :].copy(), res.x[: eng.q_u].copy(), last, curvature)

        def profile(h_vec: np.ndarray) -> float:
            z = [peak.z]

            def loss(u_vec: np.ndarray) -> Tuple[float, np.ndarray]:
                value, g, _, z[0] = eng.eval_neg_log_post(u_vec, h_vec, z_cache=z[0], need_grad=True)
                return value, g

            return float(optimize.minimize(
                loss, peak.u.copy(), method="L-BFGS-B", jac=True, options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 60},
            ).fun)

        H_h = finite_diff_hessian(peak.h, profile(peak.h), profile, eps=5e-3, min_diag=0.25)
    else:
        start = [u.copy()]
        inner = max(120, 2 * eng.q_u)

        def marginal(h_vec: np.ndarray) -> float:
            p = layer.mode(h_vec, start[0], inner, curvature)
            if np.all(np.isfinite(p.u)):
                start[0] = p.u
            return -p.log_prob

        # Central differences: the bias of a forward difference grows with the data and the search would never stop
        steps = 1e-3 * np.eye(eng.dim_h)
        res = optimize.minimize(
            marginal, h, method="BFGS", jac=lambda x: np.array([marginal(x + e) - marginal(x - e) for e in steps]) / 2e-3,
            options={"gtol": 5e-3, "maxiter": 25},
        )
        peak = layer.mode(res.x, start[0], last, curvature)
        H_h = finite_diff_hessian(
            peak.h, -peak.log_prob, lambda x: -layer.mode(x, peak.u, inner, curvature).log_prob, eps=3e-3, min_diag=0.25
        )
    # What is left of the gradient, in posterior sds: g' H^-1 g is the squared distance to the mode
    g = np.asarray(res.jac, dtype=np.float64)[-eng.dim_h :]
    ok = bool((res.success or g @ np.linalg.solve(H_h, g) < 0.05) and np.linalg.eigvalsh(H_h)[0] > 0.0)
    return peak, H_h, ok


@register_solver("cvb")
def solve_cvb(
    eng: GLLVAMPyTorchEngine,
    outer_method: str = "auto",
    outer_n_points: int = 5,
    draws: int = 1000,
    outer_draws: int = 800,
    k_stop: float = 0.7,
    seed: int = 1,
    curvature: str = "auto",
    louis_gamma: Optional[float] = None,
    fisher_draws: int = 32,
    sparse_curvature: Any = "auto",
) -> FitResult:
    """Integrate theta, a normal distribution for u, integrate h."""
    if eng.d_theta > 0 and eng.n_points < 3:  # the nodes are held in the gradient, which is right only when the rule is accurate
        raise ValueError(f"theta = 'exact' with parameters = 'normal' needs at least 3 quadrature points per latent dimension (got {eng.n_points}); 7 or more is advised.")
    t0 = time.perf_counter()
    draws = max(2, int(draws))
    rng = np.random.default_rng(int(seed))
    layer = NormalLayer(
        eng, seed, curvature, louis_gamma=louis_gamma, fisher_draws=fisher_draws, sparse_curvature=sparse_curvature
    )
    u, h = eng._smart_init()

    if eng.dim_h == 0:
        peak = layer.mode(np.zeros(0), u, 250)
        mean, factor = layer.mean(peak, *layer.mean_shift(peak))
        draws_u, draws_h = sample_from_rcm_cholesky(*factor, mean, draws, rng), np.zeros((draws, 0))
        log_ev, ok, info = peak.log_prob, peak.ok, {"outer_method": "laplace", "pareto_k_h": None}
    else:
        # Fisher Monte Carlo is piecewise constant in h: a smooth curvature finds the place, the nodes use the one asked for
        peak, H_h, ok = _find_h(layer, u, h, "louis_ggn" if str(curvature).lower() == "fisher_mc" else None)
        mean = layer.mean(peak, *layer.mean_shift(peak))[0]
        shift = mean - peak.u

        def evaluate(h_vec: np.ndarray, max_iter: int) -> Tuple[float, np.ndarray, Factor, bool]:
            p = layer.mode(h_vec, peak.u, max_iter)
            return (p.log_prob, *layer.mean(p, shift), p.ok)

        draws_u, draws_h, log_ev, info = integrate_h(
            evaluate, peak.h, H_h, peak.log_prob, outer_method, outer_n_points, outer_draws, k_stop, draws, rng
        )
        ok = bool(ok and peak.ok and np.isfinite(log_ev))

    distance = _distance([peak.factor], [eng.eval_neg_log_post(peak.u, peak.h, z_cache=peak.z)[1]])
    unit_mean, unit_sd = eng._compute_unit_scores(mean, peak.h, peak.z)
    fit = pack_fit_result(
        eng, np.concatenate([mean, peak.h]), log_ev, ok, draws_u=draws_u, draws_h=draws_h, draws=draws, unit_mean=unit_mean, unit_sd=unit_sd,
        diagnostics={
            "method": "cvb",
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": eng.n_colors,
            "shared_nodes": eng._shared.n_nodes if eng._shared is not None else None,
            **info,
            "distance_sd": distance,
            "mean_corrected": bool((mean != peak.u).any()),
            **layer.meta,
        },
    )
    fit._laplace_state = {"u_hat": peak.u.copy(), "h_hat": peak.h.copy(), "L_perm": peak.factor[0], "perm": peak.factor[1], "engine": eng}
    return fit
