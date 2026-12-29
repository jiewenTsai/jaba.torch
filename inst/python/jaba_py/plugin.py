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

    @solver("my_gvaq")
    def solve_my_gvaq(eng, points=15, maxiter=200, S_draws=1000, seed=1, **_):
        ...
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .ast_eval import eval_ast
from .engine import (
    FitResult,
    GLLVAMPyTorchEngine,
    SOLVER_REGISTRY,
    _adaptive_gvaq_maxiter,
    _compute_schur_vcov,
    _phi_dim,
    _unit_elbo_1d_gh,
    _unpack_phi,
    _vi_unit_scores,
    register_solver,
)
from .ops import gh_grid_nd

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


__all__ = [
    "FitResult",
    "GLLVAMPyTorchEngine",
    "SOLVER_REGISTRY",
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
]
