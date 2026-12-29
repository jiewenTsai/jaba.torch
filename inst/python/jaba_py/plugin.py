"""
Public Plugin SDK for `pyjaba` / `jaba.torch` custom PyTorch solvers.

External `.py` plugins (loaded via `jaba.torch::register_torch_solver()` or
`jaba.torch::torch_solver()`) import clean, stable helpers from here instead of
touching private `_underscore` internals of `jaba_py.engine`.

Example
-------
    from jaba_py.plugin import (
        solver, gh_1d, phi_dim, unpack_variational,
        elbo_1d_gh, schur_vcov, unit_scores, pack_fit_result,
    )

    @solver("my_solver")
    def solve_mine(eng, points=15, maxiter=200, S_draws=1000, seed=1, **_):
        ...

Three complete plugins, from one line to a neural encoder: examples/plugins/.
"""

from __future__ import annotations

import inspect
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize
import torch

from .ast_eval import eval_ast
from .ops import _LOG_2PI, gh_grid_nd
from .engine import (
    FitResult,
    GLLVAMPyTorchEngine,
    SOLVER_REGISTRY,
    _adaptive_gvaq_maxiter,
    _build_encoder_features,
    _compute_schur_vcov,
    _phi_dim,
    _is_eta_affine_in_theta,
    _unit_elbo_1d_gh,
    _unpack_phi,
    _vi_unit_scores,
    register_solver,
)
from .solvers_vi import require_joint_mode

# Clean public alias for decorator registration
solver = register_solver


def init_params(eng: GLLVAMPyTorchEngine) -> Tuple[np.ndarray, np.ndarray]:
    """Return smart unconstrained initial vectors (u0, h0) for Layer 2 & Layer 3."""
    return eng._smart_init()


def unpack_params(
    eng: GLLVAMPyTorchEngine,
    psi_or_u: torch.Tensor,
    h_t: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Map unconstrained parameters into natural-scale tensors plus log-priors:
        param_env, log_prior_u, log_prior_h = unpack_params(eng, psi_t)
    or:
        param_env, log_prior_u, log_prior_h = unpack_params(eng, u_t, h_t)
    """
    if h_t is None:
        u_t = psi_or_u[: eng.q_u]
        h_v = psi_or_u[eng.q_u :]
    else:
        u_t = psi_or_u
        h_v = h_t
    return eng._unpack_env(u_t, h_v)


def unit_log_joint(
    eng: GLLVAMPyTorchEngine,
    z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    unit_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluate per-unit log p(y_i | theta_i(z), u) + log N(z; 0, I) on whitened z [B, S, d_theta]."""
    return eng._unit_log_joint_cont(z, param_env, unit_idx=unit_idx)


def layer1_cov_cholesky(
    eng: GLLVAMPyTorchEngine,
    param_env: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Return lower-triangular Cholesky factor L_R [d_theta, d_theta] of Layer 1 covariance (or I)."""
    if eng.l1_cont and eng.l1_cont[0].get("cov_ast") is not None:
        cov = eval_ast(eng.l1_cont[0]["cov_ast"], param_env, context="param", device=eng.device)
        eye = torch.eye(eng.d_theta, dtype=torch.float64, device=eng.device)
        return torch.linalg.cholesky(0.5 * (cov + cov.T) + 1e-9 * eye)
    return torch.eye(eng.d_theta, dtype=torch.float64, device=eng.device)


def adaptive_maxiter(
    eng: GLLVAMPyTorchEngine,
    full_cov: Optional[bool] = None,
) -> int:
    """Recommended L-BFGS-B maxiter scaling smoothly with joint (psi, phi) problem size."""
    fc = (1 < eng.d_theta <= 8) if full_cov is None else bool(full_cov)
    n_vars = eng.q_u + eng.dim_h + eng.n_units * _phi_dim(eng.d_theta, fc)
    return _adaptive_gvaq_maxiter(n_vars)


def gh_1d(points: int = 15, device: Any = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return 1D standard-normal Gauss-Hermite nodes and weights summing to 1."""
    x_1d, lw_1d = gh_grid_nd(1, max(3, int(points)))
    return (
        torch.as_tensor(x_1d[:, 0], dtype=torch.float64, device=device),
        torch.as_tensor(np.exp(lw_1d), dtype=torch.float64, device=device),
    )


def phi_dim(d_theta: int, full_cov: bool = True) -> int:
    """Number of variational parameters per unit: mu (d), log_sd (d), optional lower-tri L."""
    return _phi_dim(int(d_theta), bool(full_cov))


def unpack_variational(
    phi: torch.Tensor,
    d_theta: int,
    full_cov: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack [B, r] variational parameters into (mu_z [B, d], log_sd_z [B, d], L_z [B, d, d])."""
    return _unpack_phi(phi, int(d_theta), bool(full_cov))


def kl_neg_gaussian(
    mu_z: torch.Tensor,
    log_sd_z: torch.Tensor,
    L_z: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form -KL(N(mu_z, L_z L_z^T) || N(0, I)) per unit (shape [B])."""
    d = float(mu_z.shape[1])
    return 0.5 * (d - (mu_z ** 2).sum(dim=1) - (L_z ** 2).sum(dim=(1, 2))) + log_sd_z.sum(dim=1)


def linear_predictor_moments(
    eng: GLLVAMPyTorchEngine,
    mu_z: torch.Tensor,
    L_z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    unit_idx: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    """
    Exact per-outcome Gaussian moments (eta_mean [B, 1, R_ov], eta_var [B, 1, R_ov])
    for ANY certified GLLVAM via affine projection on (1 + d_theta) basis points.
    Useful for custom variational bounds (e.g. Jaakkola-Jordan GVEM) or 1D quadrature.
    """
    B = mu_z.shape[0]
    z_col = mu_z.unsqueeze(1) + L_z.transpose(1, 2)
    z_basis = torch.cat([mu_z.unsqueeze(1), z_col], dim=1)
    l1_tensors = eng._build_l1_cont_tensors(z_basis, param_env, unit_idx=unit_idx)

    out: List[Dict[str, Any]] = []
    for ov in eng.outcomes:
        pk = eng.outcome_packs[ov["name"]]
        ov_env = dict(pk["env"])
        for pname in param_env:
            if pname not in pk["env"]:
                ov_env[pname] = param_env[pname]
        if unit_idx is not None:
            sub_obs = {
                k: (v[unit_idx] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == eng.n_units else v)
                for k, v in ov_env.items()
            }
            vmask = pk["mask"][unit_idx]
        else:
            sub_obs = ov_env
            vmask = pk["mask"]

        y_t = sub_obs[ov["name"]]
        eta_basis = eval_ast(
            ov["eta_ast"], sub_obs, context=pk["context"], plate_var=pk["plate"],
            l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=eng.device,
        )
        eta_mean = eta_basis[:, 0:1, :]
        eta_delta = eta_basis[:, 1:, :] - eta_mean
        eta_var = (eta_delta ** 2).sum(dim=1, keepdim=True)

        extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
        extra_t = {
            ek: eval_ast(
                east, sub_obs, context=pk["context"], plate_var=pk["plate"],
                l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=eng.device,
            )
            for ek, east in extra_dict.items()
        }
        out.append({
            "ov": ov,
            "y": y_t,
            "mask": vmask,
            "eta_mean": eta_mean,
            "eta_var": eta_var,
            "eta_sd": torch.sqrt(eta_var + 1e-16),
            "extra": extra_t,
        })
    return out


def elbo_1d_gh(
    eng: GLLVAMPyTorchEngine,
    mu_z: torch.Tensor,
    log_sd_z: torch.Tensor,
    L_z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    gh_x: torch.Tensor,
    gh_w: torch.Tensor,
    unit_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact deterministic 1D Gauss-Hermite Gaussian ELBO per unit (shape [B])."""
    return _unit_elbo_1d_gh(eng, mu_z, log_sd_z, L_z, param_env, gh_x, gh_w, unit_idx=unit_idx)


def schur_vcov(
    eng: GLLVAMPyTorchEngine,
    neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    psi_hat: np.ndarray,
    phi_hat: np.ndarray,
    S_draws: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute exact batched Schur-complement (LRVB) draws (draws_u, draws_h, meta)."""
    return _compute_schur_vcov(eng, neg_obj_fn, psi_hat, phi_hat, S_draws, rng)


def unit_scores(
    eng: GLLVAMPyTorchEngine,
    mu_det: torch.Tensor,
    L_det: torch.Tensor,
    u_det: torch.Tensor,
    h_det: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact natural-scale Layer 1 posterior mean and SD matrices [N, d_theta]."""
    return _vi_unit_scores(eng, mu_det, L_det, u_det, h_det)


def pack_fit_result(
    eng: GLLVAMPyTorchEngine,
    psi_hat: np.ndarray,
    log_evidence: float,
    converged: bool,
    draws_u: Optional[np.ndarray] = None,
    draws_h: Optional[np.ndarray] = None,
    S_draws: int = 200,
    unit_mean: Optional[np.ndarray] = None,
    unit_sd: Optional[np.ndarray] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> FitResult:
    """
    One-line FitResult builder for plugin solvers.
    Automatically handles unconstrained -> natural bijectors via `eng._to_natural_batch`.
    For point-only estimators (e.g. GVEM / IW-GVEM without SE), leave `draws_u=None, draws_h=None`.
    """
    u_hat = np.asarray(psi_hat[: eng.q_u], dtype=np.float64)
    h_hat = np.asarray(psi_hat[eng.q_u :], dtype=np.float64)
    if draws_u is None or draws_h is None:
        S_n = max(2, int(S_draws))
        du = np.repeat(u_hat[None, :], S_n, axis=0) if eng.q_u > 0 else np.zeros((S_n, 0), dtype=np.float64)
        dh = np.repeat(h_hat[None, :], S_n, axis=0) if eng.dim_h > 0 else np.zeros((S_n, 0), dtype=np.float64)
        draws_nat = eng._to_natural_batch(du, dh)
        est = draws_nat[0].copy() if draws_nat.shape[1] > 0 else np.zeros(0)
        p_nat = draws_nat.shape[1]
        vc = np.zeros((p_nat, p_nat), dtype=np.float64)
        sd_v = np.zeros(p_nat, dtype=np.float64)
    else:
        draws_nat = eng._to_natural_batch(draws_u, draws_h)
        est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
        vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])
        sd_v = np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0)

    return FitResult(
        par_names=eng.par_names,
        estimate=est,
        sd=sd_v,
        vcov=vc,
        draws=draws_nat,
        log_evidence=float(log_evidence),
        converged=bool(converged),
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics=dict(diagnostics or {}),
    )


class VariationalContext:
    """
    High-level evaluation context passed to Tier-1 `@variational_objective` functions
    and returned by `VariationalProblem.eval_context(psi, phi)`.

    Exposes model parameters, unpacked Gaussian q_i(z_i), exact -KL, affine linear-predictor
    moments, 1D-GH ELBO, and reparameterized z samples without requiring engine internals.
    """

    def __init__(
        self,
        eng: GLLVAMPyTorchEngine,
        psi_t: torch.Tensor,
        phi_t: torch.Tensor,
        full_cov: bool,
        unit_idx: Optional[torch.Tensor] = None,
        torch_gen: Optional[torch.Generator] = None,
        crn_cache: Optional[Dict[Any, torch.Tensor]] = None,
        gh_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        self.eng = eng
        self.device = eng.device
        self.d_theta = eng.d_theta
        self.full_cov = bool(full_cov)
        self.unit_idx = unit_idx
        self.n_units = int(phi_t.shape[0])
        self._gen = torch_gen
        self._crn_cache = crn_cache
        self._gh_cache = gh_cache if gh_cache is not None else {}

        self.params, self.log_prior_u, self.log_prior_h = unpack_params(eng, psi_t)
        self.log_prior = self.log_prior_u + self.log_prior_h
        self.mu, self.log_sd, self.L = unpack_variational(phi_t, eng.d_theta, self.full_cov)
        self.kl_neg = kl_neg_gaussian(self.mu, self.log_sd, self.L)
        self.entropy = 0.5 * float(eng.d_theta) * (1.0 + _LOG_2PI) + self.log_sd.sum(dim=1)
        self.has_obs = eng.has_obs_unit[unit_idx] if unit_idx is not None else eng.has_obs_unit

    def sample_z(self, K: int = 16, return_log_q: bool = False):
        """
        Draw reparameterized whitened samples z ~ q(z) of shape [B, K, d_theta].
        Set `return_log_q=True` to receive `(z, log_q)` where `log_q` has shape [B, K] (for IWAE).
        """
        K_i = max(1, int(K))
        shape = (self.n_units, K_i, self.d_theta)
        if self._crn_cache is not None:
            key = ("eps", shape)
            eps = self._crn_cache.get(key)
            if eps is None:
                eps = torch.randn(shape, generator=self._gen, dtype=torch.float64, device=self.device)
                self._crn_cache[key] = eps
        else:
            eps = torch.randn(shape, generator=self._gen, dtype=torch.float64, device=self.device)
        z = self.mu.unsqueeze(1) + torch.einsum("bij,bkj->bki", self.L, eps)
        if not return_log_q:
            return z
        log_q = -0.5 * (eps ** 2).sum(dim=2) - self.log_sd.sum(dim=1, keepdim=True) - 0.5 * float(self.d_theta) * _LOG_2PI
        return z, log_q

    def log_joint(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate log p(y_i | theta_i(z), u) + log N(z; 0, I) of shape [B, S]. Pair with `+ ctx.entropy`."""
        return unit_log_joint(self.eng, z, self.params, unit_idx=self.unit_idx)

    def log_lik(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate observation log-likelihood log p(y_i | theta_i(z), u) of shape [B, S]. Pair with `+ ctx.kl_neg`."""
        log_pz = -0.5 * (z ** 2).sum(dim=2) - 0.5 * float(self.d_theta) * _LOG_2PI
        return self.log_joint(z) - log_pz

    def elbo_1d_gh(self, points: int = 15) -> torch.Tensor:
        """Exact deterministic 1D Gauss-Hermite Gaussian ELBO per unit (shape [B])."""
        if not self._gh_cache and not _is_eta_affine_in_theta(self.eng):
            raise ValueError("elbo_1d_gh() needs a predictor that is linear in the latents; use sample_z() and log_joint().")
        pts = max(3, int(points))
        pair = self._gh_cache.get(pts)
        if pair is None:
            pair = gh_1d(pts, device=self.device)
            self._gh_cache[pts] = pair
        return elbo_1d_gh(
            self.eng, self.mu, self.log_sd, self.L, self.params, pair[0], pair[1],
            unit_idx=self.unit_idx,
        )

    def eta_moments(self) -> List[Dict[str, Any]]:
        """Exact Gaussian moments (eta_mean, eta_var, eta_sd, y, mask, extra) per outcome."""
        return linear_predictor_moments(self.eng, self.mu, self.L, self.params, unit_idx=self.unit_idx)

    def cov_cholesky(self) -> torch.Tensor:
        """Lower-triangular Cholesky factor L_R [d_theta, d_theta] of Layer 1 covariance."""
        return layer1_cov_cholesky(self.eng, self.params)

    def sum_observed(self, unit_vals: torch.Tensor, include_prior: bool = True) -> torch.Tensor:
        """Sum per-unit scalar values over observed units, optionally adding log_prior."""
        tot = torch.where(self.has_obs, unit_vals, torch.zeros_like(unit_vals)).sum()
        return tot + self.log_prior if include_prior else tot


class VariationalProblem:
    """
    Simplified Tier-2 helper for custom optimization loops (Adam, two-stage IW-GVEM)
    and custom PyTorch neural encoders (amortized VI / flows).

    Eliminates manual phi slicing, autograd L-BFGS glue, unit-score extraction, and FitResult packing.
    """

    def __init__(
        self,
        eng: GLLVAMPyTorchEngine,
        cov: str = "auto",
        seed: int = 1,
    ) -> None:
        if eng.d_theta <= 0:
            raise ValueError("VariationalProblem requires continuous Layer 1 latents (d_theta > 0).")
        if eng.C_classes > 1:
            raise ValueError(f"VariationalProblem requires continuous Layer 1 latents (C_classes={eng.C_classes}).")
        require_joint_mode("VariationalProblem", eng.unknown_scale_vars)
        self.eng = eng
        self.device = eng.device
        self.n_units = eng.n_units
        self.d_theta = eng.d_theta
        self.q_u = eng.q_u
        self.dim_h = eng.dim_h
        self.p_psi = eng.q_u + eng.dim_h
        self.full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
        self.r_phi = phi_dim(eng.d_theta, self.full_cov)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.torch_gen = torch.Generator(device=eng.device).manual_seed(self.seed)
        self._gh_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def adaptive_maxiter(self) -> int:
        return adaptive_maxiter(self.eng, self.full_cov)

    def init_psi(self, requires_grad: bool = True) -> torch.Tensor:
        u0, h0 = init_params(self.eng)
        arr = np.concatenate([u0, h0])
        return torch.tensor(arr, dtype=torch.float64, device=self.device, requires_grad=requires_grad)

    def init_phi(self, requires_grad: bool = True) -> torch.Tensor:
        phi0 = np.zeros((self.n_units, self.r_phi), dtype=np.float64)
        phi0[:, self.d_theta : 2 * self.d_theta] = -0.35
        return torch.tensor(phi0, dtype=torch.float64, device=self.device, requires_grad=requires_grad)

    def init_tensors(self, requires_grad: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.init_psi(requires_grad=requires_grad), self.init_phi(requires_grad=requires_grad)

    def encoder_features(self) -> torch.Tensor:
        """Standardized per-unit observation feature matrix [N, D_in] for PyTorch nn.Module encoders."""
        return _build_encoder_features(self.eng)

    def eval_context(
        self,
        psi_t: torch.Tensor,
        phi_t: torch.Tensor,
        unit_idx: Optional[torch.Tensor] = None,
        crn_cache: Optional[Dict[Any, torch.Tensor]] = None,
    ) -> VariationalContext:
        return VariationalContext(
            self.eng, psi_t, phi_t, self.full_cov,
            unit_idx=unit_idx, torch_gen=self.torch_gen,
            crn_cache=crn_cache, gh_cache=self._gh_cache,
        )

    def minimize_lbfgs(
        self,
        neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        psi_init: Optional[Any] = None,
        phi_init: Optional[Any] = None,
        maxiter: Optional[int] = None,
        ftol: float = 1e-11,
        gtol: float = 1e-5,
        maxcor: int = 20,
    ) -> Dict[str, Any]:
        """Run joint SciPy L-BFGS-B over (psi, phi) using PyTorch autograd."""
        p0 = self.init_psi(requires_grad=False).detach().cpu().numpy() if psi_init is None else (
            psi_init.detach().cpu().numpy() if isinstance(psi_init, torch.Tensor) else np.asarray(psi_init, dtype=np.float64)
        )
        ph0 = self.init_phi(requires_grad=False).detach().cpu().numpy() if phi_init is None else (
            phi_init.detach().cpu().numpy() if isinstance(phi_init, torch.Tensor) else np.asarray(phi_init, dtype=np.float64)
        )
        x0 = np.concatenate([p0.reshape(-1), ph0.reshape(-1)])
        eff_maxiter = self.adaptive_maxiter() if (maxiter is None or int(maxiter) <= 0) else int(maxiter)

        def fg(x_vec: np.ndarray):
            pt = torch.tensor(x_vec[: self.p_psi], dtype=torch.float64, device=self.device, requires_grad=True)
            ph = torch.tensor(
                x_vec[self.p_psi :].reshape(self.n_units, self.r_phi),
                dtype=torch.float64, device=self.device, requires_grad=True,
            )
            loss = neg_obj_fn(pt, ph)
            gp, gph = torch.autograd.grad(loss, (pt, ph))
            return float(loss.item()), np.concatenate([gp.detach().cpu().numpy(), gph.detach().cpu().numpy().reshape(-1)])

        res = optimize.minimize(
            fg, x0, method="L-BFGS-B", jac=True,
            options={"maxiter": eff_maxiter, "ftol": float(ftol), "gtol": float(gtol), "maxcor": int(maxcor)},
        )
        psi_hat = res.x[: self.p_psi].copy()
        phi_hat = res.x[self.p_psi :].reshape(self.n_units, self.r_phi).copy()
        max_grad = float(np.max(np.abs(res.jac))) if res.jac is not None else float("nan")
        conv_ok = bool(np.isfinite(res.fun) and (res.success or max_grad < 1e-2))
        return {
            "psi": psi_hat,
            "phi": phi_hat,
            "loss": float(res.fun),
            "converged": conv_ok,
            "nit": int(res.nit),
            "maxiter_used": int(eff_maxiter),
            "hit_maxiter": bool((not conv_ok) and int(res.nit) >= eff_maxiter),
            "max_grad": max_grad,
        }

    def finish(
        self,
        psi: Any,
        phi: Any,
        log_evidence: float,
        converged: bool = True,
        se: str = "schur",
        neg_obj_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        S_draws: int = 1000,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> FitResult:
        """Compute optional Schur SEs + person scores and return a complete FitResult."""
        psi_np = psi.detach().cpu().numpy().copy() if isinstance(psi, torch.Tensor) else np.asarray(psi, dtype=np.float64).copy()
        phi_np = phi.detach().cpu().numpy().copy() if isinstance(phi, torch.Tensor) else np.asarray(phi, dtype=np.float64).copy()

        draws_u, draws_h = None, None
        se_meta: Dict[str, Any] = {"se_method": "none"}
        if se == "schur" and neg_obj_fn is not None and self.p_psi > 0:
            draws_u, draws_h, se_meta = schur_vcov(self.eng, neg_obj_fn, psi_np, phi_np, int(S_draws), self.rng)

        with torch.no_grad():
            phi_t = torch.tensor(phi_np, dtype=torch.float64, device=self.device)
            mu_d, _, L_d = unpack_variational(phi_t, self.d_theta, self.full_cov)
            u_t = torch.tensor(psi_np[: self.q_u], dtype=torch.float64, device=self.device)
            h_t = torch.tensor(psi_np[self.q_u :], dtype=torch.float64, device=self.device)
        u_m, u_s = unit_scores(self.eng, mu_d, L_d, u_t, h_t)

        diag_out = {
            "cov_type": "full" if self.full_cov else "diag",
            **se_meta,
            **(diagnostics or {}),
        }
        return pack_fit_result(
            self.eng, psi_np, log_evidence=float(log_evidence), converged=bool(converged),
            draws_u=draws_u, draws_h=draws_h, S_draws=int(S_draws),
            unit_mean=u_m, unit_sd=u_s, diagnostics=diag_out,
        )


def variational_objective(
    name: str,
    se: str = "schur",
    use_prior: bool = True,
    cov: str = "auto",
    ridge: float = 0.0,
) -> Callable:
    """
    Tier-1 decorator: write ONLY the per-unit variational objective `fn(ctx, ...) -> Tensor[N]`.
    Automatically handles initialization, full-Cholesky q_i packing, adaptive L-BFGS-B,
    exact batched Schur-complement SEs, person scores, and FitResult packaging.

    Example
    -------
        from jaba_py.plugin import variational_objective

        @variational_objective("my_mc_elbo", se="schur")
        def my_elbo(ctx, K=16):
            z = ctx.sample_z(K)
            return ctx.log_lik(z).mean(dim=1) + ctx.kl_neg
    """
    default_se = str(se)
    default_use_prior = bool(use_prior)
    default_cov = str(cov)
    default_ridge = float(ridge)

    def _decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        fn_param_names = [
            p.name for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        user_arg_names = set(fn_param_names[1:]) if fn_param_names else set()

        def _wrapped_solver(
            eng: GLLVAMPyTorchEngine,
            maxiter: Optional[int] = None,
            S_draws: int = 1000,
            seed: int = 1,
            **kwargs: Any,
        ) -> FitResult:
            t0 = time.perf_counter()
            cov_in = kwargs.get("cov")
            cov_use = default_cov if (cov_in is None or str(cov_in) == "auto") else str(cov_in)
            se_in = kwargs.get("se")
            se_use = default_se if (se_in is None or str(se_in) == "auto") else str(se_in)
            prior_use = bool(kwargs.get("use_prior", default_use_prior))
            ridge_use = float(kwargs.get("ridge", default_ridge))

            prob = VariationalProblem(eng, cov=cov_use, seed=int(seed))
            crn_cache: Dict[Any, torch.Tensor] = {}
            fn_kwargs = {k: kwargs[k] for k in user_arg_names if k in kwargs}

            def neg_obj(psi_t: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
                ctx = prob.eval_context(psi_t, phi_t, crn_cache=crn_cache)
                u_vals = fn(ctx, **fn_kwargs)
                obj = ctx.sum_observed(u_vals, include_prior=prior_use)
                if ridge_use > 0.0:
                    obj = obj - ridge_use * (psi_t ** 2).sum()
                return -obj

            opt_res = prob.minimize_lbfgs(neg_obj, maxiter=maxiter)
            return prob.finish(
                opt_res["psi"], opt_res["phi"],
                log_evidence=-opt_res["loss"],
                converged=opt_res["converged"],
                se=se_use,
                neg_obj_fn=neg_obj if se_use == "schur" else None,
                S_draws=int(S_draws),
                diagnostics={
                    "method": name,
                    "fit_sec": time.perf_counter() - t0,
                    "nit": opt_res["nit"],
                    "maxiter_used": opt_res["maxiter_used"],
                    "hit_maxiter": opt_res["hit_maxiter"],
                    "max_grad": opt_res["max_grad"],
                    "use_prior": prior_use,
                },
            )

        _wrapped_solver._plugin_accepted_args = user_arg_names | {
            "maxiter", "se", "use_prior", "cov", "ridge", "S_draws", "seed",
        }
        register_solver(name)(_wrapped_solver)
        return fn

    return _decorator


__all__ = [
    "FitResult",
    "GLLVAMPyTorchEngine",
    "SOLVER_REGISTRY",
    "VariationalContext",
    "VariationalProblem",
    "adaptive_maxiter",
    "elbo_1d_gh",
    "gh_1d",
    "init_params",
    "kl_neg_gaussian",
    "layer1_cov_cholesky",
    "linear_predictor_moments",
    "pack_fit_result",
    "phi_dim",
    "register_solver",
    "schur_vcov",
    "solver",
    "unit_log_joint",
    "unit_scores",
    "unpack_params",
    "unpack_variational",
    "variational_objective",
]
