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
from .ops import _LOG_2PI, _lagrange_weights, gh_grid_nd, psis_smooth_log_weights
from .solvers_vi import _distance, pack_fit_result, settle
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
        self.wanted = np.zeros(eng.q_u)  # the first step from the mode towards the mean, in sds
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
            value, g, _, z = eng.eval_neg_log_post(to_u(x), h, z_cache=self.z, need_grad=True)
            if not (np.isfinite(value) and np.isfinite(g).all()):  # a step so long that the density is 0 there
                return np.inf, np.zeros_like(x)
            self.z = z
            return value, g if factor is None else whiten_gradient(*factor, g)

        # Near the mode of the last h a full step x - g is Newton's, and the gradient is the distance to the mode in posterior sds
        x, (value, g) = np.zeros(eng.q_u), loss(np.zeros(eng.q_u))
        if not np.isfinite(value):  # an h so far out that the density is 0: the search over h steps back
            q = eng.q_u
            return Peak(h, start, factor or (np.eye(q), np.arange(q)), -np.inf, self.z, False)
        ok = False
        while factor is not None and not ok:
            new_value, new_g = loss(x - g)
            if not (np.isfinite(new_value) and np.linalg.norm(new_g) < 0.5 * np.linalg.norm(g)):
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
            try:
                ev = [self.eng.eval_neg_log_post(peak.u + shift + e, peak.h, z_cache=peak.z, newton_steps=3) for e in draws]
            except torch.linalg.LinAlgError:  # a draw where a unit has no posterior
                ev = []
            if not ev or not all(np.isfinite(v[0]) and np.isfinite(v[1]).all() for v in ev):  # too weakly identified for the steps
                self.wanted[:] = np.inf
                return np.zeros(self.eng.q_u), 0.0
            loss_mode = float(np.mean([v[0] for v in ev])) if loss_mode is None else loss_mode
            g = np.mean([v[1] for v in ev], axis=0)
            step = solve_from_rcm_cholesky(*peak.factor, g)
            if not shift.any():
                self.wanted = np.abs(step) / np.sqrt(np.mean(draws**2, axis=0))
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

    def off_centre(self, moved: bool) -> Dict[str, Any]:
        """The variables that stay at the mode although their mean is elsewhere, and how far, in sds.

        In 139 fits of 14 models beside NUTS, all 27 that did not move were off by 0.26 to 1.3 sds, the 112 others by 0.3 at most.
        """
        far = {} if moved else {str(b["var"]): float(self.wanted[i:j].max()) for b, i, j, _ in self.eng.u_slices if j > i}
        far = {k: v for k, v in far.items() if v > 0.2}
        return {"not_normal": sorted(far), "off_centre": max(far.values(), default=0.0)}


# --- Integrators over h: nodes in the coordinates of p(h | y), centre h_hat and spread S ---

def grid_nodes(dim: int, points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Product Gauss-Hermite nodes z, and log weights for a density of z."""
    z, log_w = gh_grid_nd(dim, points)
    return z, log_w + 0.5 * np.sum(z ** 2, axis=1) + 0.5 * dim * _LOG_2PI


def bend(z: np.ndarray, width: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A smooth stretch of each axis, with slope `width[0]` far above 0 and `width[1]` far below, and its log Jacobian."""
    mid, half, root = width.sum(axis=0) / 2.0, (width[0] - width[1]) / 2.0, np.sqrt(z**2 + 1.0)
    return mid * z + half * (root - 1.0), np.log(mid + half * z / root).sum(axis=1)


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
        # The outermost nodes of each axis go where the density has the height that it has there for a normal: a log sd that may be
        # near 0 has a long tail below, and none above
        width, edge = np.ones((2, dim)), z.max()
        for k in range(dim):
            for _ in range(2):
                for side, sign in enumerate((1.0, -1.0)):
                    at = np.zeros((1, dim))
                    at[0, k] = sign * edge
                    drop = log_prob_hat - evaluate(h_hat + S @ bend(at, width)[0][0], 100)[0]
                    width[side, k] *= np.clip(edge / math.sqrt(2.0 * max(drop, 1e-9)), 0.5, 2.0) if np.isfinite(drop) else 0.5
        x, log_jac = bend(z, width)
        log_w = log_w + log_jac
    else:
        # A width per side from the drop at 4 sds: a log sd whose prior sd may be zero has a long left tail only
        width = np.ones((2, dim))
        for k in range(dim):
            for side, sign in enumerate((1.0, -1.0)):
                drop = log_prob_hat - evaluate(h_hat + 4.0 * sign * S[:, k], 100)[0]
                width[side, k] = np.clip(4.0 / math.sqrt(2.0 * max(drop, 1e-9)), 1.0, 3.0) if np.isfinite(drop) else 1.0
        z, log_w = t_nodes(dim, int(outer_draws), width, int(rng.integers(2**31)))
        x = z

    nodes = h_hat[None, :] + x @ S.T
    found = [evaluate(h, 120 if grid else 100) for h in nodes]
    log_prob = np.array([f[0] for f in found])
    log_prob[~np.isfinite(log_prob)] = log_prob[np.isfinite(log_prob)].min() - 50.0  # no density there
    u = np.array([f[1] for f in found]).reshape(len(found), -1)
    info: Dict[str, Any] = {"outer_method": method, "outer_nodes": len(found), "pareto_k_h": None, "inner_failures": sum(not f[3] for f in found)}

    if grid:
        total = log_prob + log_det_S + log_w
        log_ev = float(total.max() + np.log(np.sum(np.exp(total - total.max()))))
        # p(h | y) = N(z; 0, I) exp(r(z)): the rule already evaluated r at its nodes, so
        # draw z from the normal and reweight by the interpolated r (nodes are not draws).
        r = log_prob + log_jac + 0.5 * np.sum(z ** 2, axis=1) + 0.5 * dim * _LOG_2PI
        z_all = rng.standard_normal((20 * draws, dim))
        r_all = np.clip(_lagrange_weights(z_all, int(n_points)) @ r, r.min(), r.max())
        p = np.exp(r_all - r_all.max())
        z_s = z_all[rng.choice(len(z_all), size=draws, replace=True, p=p / p.sum())]
        draws_h = h_hat[None, :] + bend(z_s, width)[0] @ S.T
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


class HyperLayer:
    """-log p(y, h) with theta integrated out and u normal (Laplace): the layer of h. Without u, theta alone is integrated out.

    `prior` of h: "free", its density on the free scale; "natural", on the scale of the parameters themselves; "none".
    """

    def __init__(self, inside: NormalLayer, u: np.ndarray, prior: str = "free") -> None:
        self.eng, self.inside, self.u, self.prior, self.best = inside.eng, inside, u.copy(), prior, -np.inf

    def mode(self, h: np.ndarray, curvature: Optional[str] = "hessian") -> Peak:
        before = self.inside.factor, self.inside.z
        p = self.inside.mode(h, self.u, max(180, 3 * self.eng.q_u), curvature)
        if np.isfinite(p.u).all() and p.log_prob > self.best - 10.0:
            self.u, self.best = p.u, max(self.best, p.log_prob)
        else:  # a trial step of the search, far out: the next one starts from the last good place
            self.inside.factor, self.inside.z = before
        return p

    def _less(self, h_t: torch.Tensor) -> torch.Tensor:
        """What the engine counts of the prior of h, on the free scale, and this layer does not."""
        at = lambda jacobian: self.eng._unpack_env(torch.as_tensor(self.u, device=h_t.device), h_t, jacobian)[2]
        return 0.0 * h_t.sum() if self.prior == "free" else at(True) - (at(False) if self.prior == "natural" else 0.0)

    def value_grad(self, h: np.ndarray) -> Tuple[float, np.ndarray]:
        h_t = torch.tensor(h, dtype=torch.float64, device=self.eng.device)
        g, less = torch.func.grad_and_value(self._less)(h_t)
        if self.eng.q_u == 0:
            value, _, own, self.inside.z = self.eng.eval_neg_log_post(self.u, h, z_cache=self.inside.z)
        else:
            p = self.mode(h)
            if not (np.isfinite(p.log_prob) and np.isfinite(p.u).all()):
                return np.inf, np.zeros_like(h)
            value, own = -p.log_prob, self.eng.marginal(p.u, h).profile(np.concatenate([p.u, h]))
        return value + float(less), own + g.cpu().numpy()

    def curvature(self, h: np.ndarray) -> np.ndarray:
        h_t = torch.tensor(h, dtype=torch.float64, device=self.eng.device)
        if self.eng.q_u == 0:
            H = self.eng.marginal(self.u, h).curvature(h)
        else:
            u = self.mode(h).u
            H = self.eng.marginal(u, h).profile(np.concatenate([u, h]), hessian=True)
        return H + torch.func.hessian(self._less)(h_t).cpu().numpy()

    def rough(self, h: np.ndarray) -> np.ndarray:
        """`curvature()` without the part of log|H_uu|: enough for the steps, and no third derivatives. Not for the width of
        p(h | y): near a small sd of a random effect it is several times too flat."""
        if self.eng.q_u == 0:
            return self.curvature(h)
        q, h_t = self.eng.q_u, torch.tensor(h, dtype=torch.float64, device=self.eng.device)
        u = self.mode(h).u
        H = self.eng.marginal(u, h).curvature(np.concatenate([u, h]))
        return H[q:, q:] - H[q:, :q] @ np.linalg.solve(H[:q, :q], H[:q, q:]) + torch.func.hessian(self._less)(h_t).cpu().numpy()

    def moved(self, h: np.ndarray) -> bool:
        return self.eng.q_u == 0 and self.eng.refine_nodes(self.u, h)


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
    eng.check_nodes()
    t0 = time.perf_counter()
    draws = max(2, int(draws))
    rng = np.random.default_rng(int(seed))
    new_layer = lambda: NormalLayer(  # noqa: E731
        eng, seed, curvature, louis_gamma=louis_gamma, fisher_draws=fisher_draws, sparse_curvature=sparse_curvature
    )
    layer = new_layer()
    u, h = eng._smart_init()

    if eng.dim_h == 0:
        peak = layer.mode(np.zeros(0), u, 250)
        while (other := eng.better_signs(peak.u, peak.h)) is not None:
            layer = new_layer()
            peak = layer.mode(np.zeros(0), other[0], 250)
        mean, factor = layer.mean(peak, *layer.mean_shift(peak))
        draws_u, draws_h = sample_from_rcm_cholesky(*factor, mean, draws, rng), np.zeros((draws, 0))
        log_ev, ok, info = peak.log_prob, peak.ok, {"outer_method": "laplace", "pareto_k_h": None}
    else:
        over = HyperLayer(layer, u)
        h_hat, found, H_h = settle(over, h, 50)
        while (other := eng.better_signs(over.u, h_hat)) is not None:
            layer = new_layer()
            over = HyperLayer(layer, other[0])
            h_hat, found, H_h = settle(over, other[1], 50)
        ok = H_h is not None and found["converged"]
        peak = over.mode(h_hat, None)
        H_h = np.eye(eng.dim_h) if H_h is None else H_h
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
            **eng.node_quality(mean, peak.h, peak.z),
            "distance_sd": distance,
            "mean_corrected": bool((mean != peak.u).any()),
            **layer.off_centre(moved=bool((mean != peak.u).any())),
            **layer.meta,
        },
    )
    fit._laplace_state = {"u_hat": peak.u.copy(), "h_hat": peak.h.copy(), "L_perm": peak.factor[0], "perm": peak.factor[1], "engine": eng}
    return fit
