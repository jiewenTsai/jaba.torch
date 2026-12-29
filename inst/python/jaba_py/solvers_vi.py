"""
Variational Inference solvers (`iwvi`, `gva`, `gvaq`, `amvi`), Schur-complement (LRVB)
covariance, and QMC marginal Hessian standard errors for `GLLVAMPyTorchEngine`.

Extracted from `engine.py` to separate 3-layer Laplace/CVB core orchestration from
variational inference solvers while preserving all public imports and `SOLVER_REGISTRY`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, optimize

from .ast_eval import eval_ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import FitResult, GLLVAMPyTorchEngine


def _resolve_pretrain_dtype(pretrain_dtype: Any, device: torch.device) -> torch.dtype:
    """Resolve VI pretraining dtype ('auto' -> float32 on CUDA/MPS, float64 on CPU)."""
    if isinstance(pretrain_dtype, torch.dtype):
        return pretrain_dtype
    s = str(pretrain_dtype or "auto").strip().lower()
    if s in ("float32", "fp32", "f32", "single"):
        return torch.float32
    if s in ("float64", "fp64", "f64", "double"):
        return torch.float64
    if s == "auto":
        return torch.float32 if device.type in ("cuda", "mps") else torch.float64
    raise ValueError(f"Unsupported pretrain_dtype '{pretrain_dtype}'; use 'auto', 'float32', or 'float64'.")


def _make_fit_result(**kwargs: Any) -> "FitResult":
    from .engine import FitResult
    return FitResult(**kwargs)
from .ops import (
    _LOG_2PI,
    compiled_kernels,
    gh_grid_nd,
    maybe_compile,
    outcome_loglik_safe,
)
from .sparse_hess import (
    eval_colored_hessian,
    greedy_distance2_coloring,
    rcm_cholesky,
    sample_from_rcm_cholesky,
)

_INDEP_PRIORS = {
    "normal", "lognormal", "half_normal", "student_t", "half_t",
    "cauchy", "half_cauchy", "exponential", "gamma", "inv_gamma",
    "beta", "beta_proportion", "uniform", "weibull", "logistic",
    "double_exponential", "asymmetric_laplace",
}


def _vi_cond_coloring(
    eng: GLLVAMPyTorchEngine,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Conditional-on-z Hessian sparsity for Layer 2 parameters `u` (Quick Win 1).
    When Layer 1 latents z are held fixed, item-plate blocks decouple across items,
    dropping e.g. 40-item MGRM from 160 colors to 4 colors (40x speedup).
    Falls back safely to `eng.color_groups` whenever blocks are coupled or non-plate.
    """
    q = eng.q_u
    if q <= 12 or eng.n_colors <= 12 or len(eng.u_slices) == 0:
        return eng.hess_rows, eng.hess_cols, eng.color_groups

    # Detect item-plate dimension shared across all Layer 2 blocks
    plate_sizes = set()
    global_indices: List[int] = []
    item_cliques: Dict[int, List[int]] = {}
    for blk, a, b, shp in eng.u_slices:
        dist = str(blk.get("dist", ""))
        ord_ax = blk.get("ordered_axis")
        fix_raw = blk.get("fix_vals")
        if dist not in _INDEP_PRIORS or fix_raw is not None:
            return eng.hess_rows, eng.hess_cols, eng.color_groups
        if ord_ax is not None and int(ord_ax) == 1:
            return eng.hess_rows, eng.hess_cols, eng.color_groups
        if len(shp) >= 1 and shp[0] > 1:
            plate_sizes.add(int(shp[0]))
            for loc in range(b - a):
                coords = np.unravel_index(loc, shp, order="F")
                item_cliques.setdefault(int(coords[0]), []).append(a + loc)
        else:
            global_indices.extend(range(a, b))

    if len(plate_sizes) != 1:
        return eng.hess_rows, eng.hess_cols, eng.color_groups
    J_plate = next(iter(plate_sizes))
    if J_plate < 4 or len(global_indices) > 12:
        return eng.hess_rows, eng.hess_cols, eng.color_groups

    # Verify ALL outcomes share a single explicit item-index variable (present in pk["env"] as a
    # 3D [N, 1, R_ov] observation index tensor) and EVERY occurrence of every plate-indexed
    # Layer 2 variable in every outcome AST is strictly indexed on axis 0 by that exact symbol
    # (prevents corrupting dense regression blocks like `X %*% beta` or aliasing crossed plates).
    plated_u_vars = {
        str(blk["var"]) for blk, _, _, shp in eng.u_slices if len(shp) >= 1 and shp[0] > 1
    }
    used_item_syms: set = set()

    def _ast_plate_safe(node: Any, valid_idx_syms: set) -> bool:
        if not isinstance(node, dict):
            return True
        k = node.get("kind")
        if k == "var":
            return str(node.get("name", "")) not in plated_u_vars
        if k == "index":
            tgt = node.get("target")
            idx_list = node.get("idx") or []
            if isinstance(tgt, dict) and tgt.get("kind") == "var" and str(tgt.get("name", "")) in plated_u_vars:
                if len(idx_list) == 0:
                    return False
                ix0 = idx_list[0]
                if not (isinstance(ix0, dict) and ix0.get("kind") == "var"):
                    return False
                iname = str(ix0.get("name", ""))
                if iname not in valid_idx_syms:
                    return False
                used_item_syms.add(iname)
                return all(_ast_plate_safe(ix, valid_idx_syms) for ix in idx_list[1:])
            return _ast_plate_safe(tgt, valid_idx_syms) and all(_ast_plate_safe(ix, valid_idx_syms) for ix in idx_list)
        if k == "call":
            return all(_ast_plate_safe(a, valid_idx_syms) for a in (node.get("args") or []))
        return True

    for ov in eng.outcomes:
        pk = eng.outcome_packs[ov["name"]]
        if pk["r_max"] > J_plate:
            return eng.hess_rows, eng.hess_cols, eng.color_groups
        valid_idx_syms = {
            kn for kn, kv in pk["env"].items()
            if isinstance(kv, torch.Tensor) and kv.ndim == 3 and kv.shape[0] == eng.n_units
            and kv.shape[2] == pk["r_max"] and kv.dtype in (torch.long, torch.int32, torch.int64)
            and kn != ov.get("plate")
        }
        if not _ast_plate_safe(ov.get("eta_ast"), valid_idx_syms):
            return eng.hess_rows, eng.hess_cols, eng.color_groups
        extra_d = ov.get("extra_asts") if isinstance(ov.get("extra_asts"), dict) else {}
        for east in extra_d.values():
            if not _ast_plate_safe(east, valid_idx_syms):
                return eng.hess_rows, eng.hess_cols, eng.color_groups
    if len(used_item_syms) != 1:
        return eng.hess_rows, eng.hess_cols, eng.color_groups

    rows_l: List[int] = []
    cols_l: List[int] = []
    for clq in item_cliques.values():
        full_clq = clq + global_indices
        for r in full_clq:
            for c in full_clq:
                rows_l.append(r)
                cols_l.append(c)
    if global_indices:
        for r in global_indices:
            for c in global_indices:
                rows_l.append(r)
                cols_l.append(c)
    rows_arr = np.asarray(rows_l, dtype=np.int64)
    cols_arr = np.asarray(cols_l, dtype=np.int64)
    c_groups = greedy_distance2_coloring(q, rows_arr, cols_arr)
    if len(c_groups) >= eng.n_colors:
        return eng.hess_rows, eng.hess_cols, eng.color_groups
    return rows_arr, cols_arr, c_groups


def _phi_dim(d_theta: int, full_cov: bool) -> int:
    if full_cov and d_theta > 1:
        return 2 * d_theta + (d_theta * (d_theta - 1)) // 2
    return 2 * d_theta


_TRIL_IDX_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}


def _unpack_phi(
    phi_t: torch.Tensor,
    d_theta: int,
    full_cov: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack [B, r] variational parameters into (mu_z [B, d], log_sd_z [B, d], L_z [B, d, d])."""
    B = phi_t.shape[0]
    mu_z = phi_t[:, :d_theta]
    lsd_z = torch.clamp(phi_t[:, d_theta : 2 * d_theta], -5.0, 2.5)
    sd_z = torch.exp(lsd_z)
    L_z = torch.diag_embed(sd_z)
    if full_cov and d_theta > 1:
        tril_vals = phi_t[:, 2 * d_theta :]
        ckey = (d_theta, phi_t.device)
        tril_idx = _TRIL_IDX_CACHE.get(ckey)
        if tril_idx is None:
            tril_idx = torch.tril_indices(d_theta, d_theta, offset=-1, device=phi_t.device)
            _TRIL_IDX_CACHE[ckey] = tril_idx
        L_off = torch.zeros((B, d_theta, d_theta), dtype=phi_t.dtype, device=phi_t.device)
        L_off[:, tril_idx[0], tril_idx[1]] = tril_vals
        L_z = L_z + L_off
    return mu_z, lsd_z, L_z


def _is_eta_affine_in_theta(eng: GLLVAMPyTorchEngine, tol: float = 1e-5) -> bool:
    """
    Numerically certify whether every outcome predictor eta_ij(theta_i) is affine
    in continuous Layer 1 whitened latents z_i (required for exact 1D-GH collapse).
    Detects quadratic unfolding terms, neural MLPs, splines, and theta_1 * theta_2
    interactions via second finite differences on a small probe batch.
    """
    d = eng.d_theta
    if d <= 0:
        return True
    with torch.no_grad():
        obs_units = torch.nonzero(eng.has_obs_unit, as_tuple=False).squeeze(-1)
        if int(obs_units.numel()) == 0:
            return True
        b_idx = obs_units[: min(16, int(obs_units.numel()))]
        B = int(b_idx.numel())
        u_init, h_init = eng._smart_init()
        # Deterministic slight offset avoids accidental zero weights (e.g. w = 0)
        rng_p = np.random.default_rng(1729)
        u_p = torch.tensor(u_init + rng_p.normal(0.0, 0.15, size=u_init.shape), dtype=torch.float64, device=eng.device)
        h_p = torch.tensor(h_init + rng_p.normal(0.0, 0.05, size=h_init.shape), dtype=torch.float64, device=eng.device)
        param_env, _, _ = eng._unpack_env(u_p, h_p)

        mu_0 = torch.full((B, 1, d), 0.25, dtype=torch.float64, device=eng.device)
        pts = [mu_0]
        delta = 0.65
        for k in range(d):
            e_k = torch.zeros((B, 1, d), dtype=torch.float64, device=eng.device)
            e_k[:, :, k] = delta
            pts.append(mu_0 + e_k)
            pts.append(mu_0 - e_k)
        has_cross = d >= 2
        if has_cross:
            e_01 = torch.zeros((B, 1, d), dtype=torch.float64, device=eng.device)
            e_01[:, :, 0] = delta
            e_01[:, :, 1] = delta
            pts.append(mu_0 + e_01)

        z_probe = torch.cat(pts, dim=1)  # [B, 1 + 2*d (+1), d]
        l1_tensors = eng._build_l1_cont_tensors(z_probe, param_env, unit_idx=b_idx)

        for ov in eng.outcomes:
            pk = eng.outcome_packs[ov["name"]]
            ov_env = dict(pk["env"])
            for pname in param_env:
                if pname not in pk["env"]:
                    ov_env[pname] = param_env[pname]
            sub_obs = {
                k: (v[b_idx] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == eng.n_units else v)
                for k, v in ov_env.items()
            }
            vmask = pk["mask"][b_idx].to(torch.bool)
            eta = pk["eta_fn"](sub_obs, l1_tensors, B)  # [B, P, R_ov]
            if eta.ndim == 2:
                eta = eta.unsqueeze(1)
            if eta.shape[1] == 1:
                continue
            eta_0 = eta[:, 0, :]
            scale = torch.clamp(eta.abs().max(), min=1.0).item()
            for k in range(d):
                eta_p = eta[:, 1 + 2 * k, :]
                eta_m = eta[:, 2 + 2 * k, :]
                sec = (eta_p + eta_m - 2.0 * eta_0).abs()
                sec = torch.where(vmask.squeeze(1), sec, torch.zeros_like(sec))
                if float(sec.max().item()) > tol * scale:
                    return False
            if has_cross:
                eta_01 = eta[:, 1 + 2 * d, :]
                eta_1 = eta[:, 1, :]
                eta_2 = eta[:, 3, :]
                cross = (eta_01 - eta_1 - eta_2 + eta_0).abs()
                cross = torch.where(vmask.squeeze(1), cross, torch.zeros_like(cross))
                if float(cross.max().item()) > tol * scale:
                    return False
    return True


def _sobol_normal_particles(
    K_qmc: int,
    d: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Antithetic scrambled Sobol quasi-Monte-Carlo N(0, I_d) draws [K_qmc, d]."""
    half = max(2, int(K_qmc) // 2)
    eng_sob = torch.quasirandom.SobolEngine(dimension=int(d), scramble=True, seed=int(seed) + 104729)
    u = eng_sob.draw(half).to(dtype=torch.float64, device=device)
    u = torch.clamp(u, 1e-6, 1.0 - 1e-6)
    z_half = torch.special.ndtri(u)
    return torch.cat([z_half, -z_half], dim=0)


def _unit_elbo_1d_gh(
    eng: GLLVAMPyTorchEngine,
    mu_z: torch.Tensor,
    lsd_z: torch.Tensor,
    L_z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    gh_x: torch.Tensor,
    gh_w: torch.Tensor,
    unit_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact deterministic 1D Gauss-Hermite Gaussian ELBO for ANY certified GLLVAM.
    Exploits GLLVAM affinity of eta in theta: evaluates eta_ast on just (1 + d_theta)
    basis points [mu_z, mu_z + L_z[:, :, k]] to recover exact mean and SD of eta_ij
    under full-Cholesky q(z_i) = N(mu_i, L_i L_i^T), then integrates each outcome
    with 1D Gauss-Hermite quadrature. Zero Monte Carlo noise, scales to any d_theta.
    """
    B = mu_z.shape[0]
    d = eng.d_theta
    # z_basis: [B, 1 + d, d]
    z_col = mu_z.unsqueeze(1) + L_z.transpose(1, 2)  # [B, d, d]: slice k is mu_z + L[:, :, k]
    z_basis = torch.cat([mu_z.unsqueeze(1), z_col], dim=1)
    l1_tensors = eng._build_l1_cont_tensors(z_basis, param_env, unit_idx=unit_idx)

    e_ll_total = torch.zeros(B, dtype=torch.float64, device=eng.device)
    gh_x_v = gh_x.view(1, -1, 1)
    gh_w_v = gh_w.view(1, -1, 1)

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
        eta_basis, extra_t = eng._eval_outcome_asts(pk, sub_obs, l1_tensors, B)  # [B, 1 + d, R_ov]
        eta_mean = eta_basis[:, 0:1, :]
        eta_delta = eta_basis[:, 1:, :] - eta_mean
        eta_sd = torch.sqrt((eta_delta ** 2).sum(dim=1, keepdim=True) + 1e-16)
        eta_gh = eta_mean + eta_sd * gh_x_v  # [B, Q_gh, R_ov]
        ll_gh = outcome_loglik_safe(y_t, eta_gh, vmask, ov["dist"], ov["link"], extra_t)
        e_ll_total = e_ll_total + (ll_gh * gh_w_v).sum(dim=1).sum(dim=1)

    # Exact closed-form E_q[log p(z)] + H(q) in whitened z-space:
    # E_q[-0.5 ||z||^2] - 0.5*d*log(2pi) + 0.5*d*(1 + log(2pi)) + sum(log_sd_z)
    # = 0.5 * (d - ||mu_z||^2 - ||L_z||_F^2) + sum(log_sd_z)
    kl_neg = 0.5 * (float(d) - (mu_z ** 2).sum(dim=1) - (L_z ** 2).sum(dim=(1, 2))) + lsd_z.sum(dim=1)
    return e_ll_total + kl_neg


def _vi_unit_scores(
    eng: GLLVAMPyTorchEngine,
    mu_det: torch.Tensor,
    L_det: torch.Tensor,
    u_det: torch.Tensor,
    h_det: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact posterior mean & SD of Layer 1 natural latents under full-Cholesky q(z_i)."""
    d = eng.d_theta
    with torch.no_grad():
        p_env, _, _ = eng._unpack_env(u_det, h_det)
        z_col = mu_det.unsqueeze(1) + L_det.transpose(1, 2)
        z_basis = torch.cat([mu_det.unsqueeze(1), z_col], dim=1)
        l1_basis = eng._build_l1_cont_tensors(z_basis, p_env)
        means, sds = [], []
        for spec_c in eng.l1_cont:
            tv = l1_basis[spec_c["var"]]  # [N, 1 + d, nc]
            mv = tv[:, 0, :]
            dv = tv[:, 1:, :] - mv.unsqueeze(1)
            sv = torch.sqrt((dv ** 2).sum(dim=1).clamp(min=0.0))
            for cc in range(mv.shape[1]):
                means.append(mv[:, cc].cpu().numpy())
                sds.append(sv[:, cc].cpu().numpy())
        return np.column_stack(means), np.column_stack(sds)


def _detect_item_sliced_schur(
    eng: GLLVAMPyTorchEngine,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], int, List[List[int]], List[int]]]:
    """
    Certify whether exact item-sliced Schur SE is mathematically valid:
    single rectangular outcome with canonical 1..J item columns and strictly item-local
    Layer 2 blocks (no cross-item coupling, no fix(), no ordered on axis 1).
    Returns (ov, pk, J_plate, item_psi_idx, global_psi_idx) or None.
    """
    if len(eng.outcomes) != 1 or len(eng.u_slices) == 0:
        return None
    ov = eng.outcomes[0]
    pk = eng.outcome_packs[ov["name"]]
    J_plate = int(pk["r_max"])
    if J_plate < 4:
        return None

    plated_u_vars = set()
    item_psi_idx: List[List[int]] = [[] for _ in range(J_plate)]
    global_psi_idx: List[int] = list(range(eng.q_u, eng.q_u + eng.dim_h))

    for blk, a_s, b_s, shp in eng.u_slices:
        dist = str(blk.get("dist", ""))
        ord_ax = blk.get("ordered_axis")
        fix_raw = blk.get("fix_vals")
        if len(shp) >= 1 and shp[0] == J_plate:
            if dist not in _INDEP_PRIORS or fix_raw is not None or (ord_ax is not None and int(ord_ax) == 1):
                return None
            plated_u_vars.add(str(blk["var"]))
            for loc in range(b_s - a_s):
                coords = np.unravel_index(loc, shp, order="F")
                item_psi_idx[int(coords[0])].append(a_s + loc)
        else:
            global_psi_idx.extend(range(a_s, b_s))

    if not plated_u_vars:
        return None

    # Verify AST plate safety AND single canonical item index column
    valid_idx_syms = {
        kn for kn, kv in pk["env"].items()
        if isinstance(kv, torch.Tensor) and kv.ndim == 3 and kv.shape[0] == eng.n_units
        and kv.shape[2] == J_plate and kv.dtype in (torch.long, torch.int32, torch.int64)
        and kn != ov.get("plate")
    }
    used_syms: set = set()

    def _ast_ok(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        k = node.get("kind")
        if k == "var":
            return str(node.get("name", "")) not in plated_u_vars
        if k == "index":
            tgt = node.get("target")
            idx_list = node.get("idx") or []
            if isinstance(tgt, dict) and tgt.get("kind") == "var" and str(tgt.get("name", "")) in plated_u_vars:
                if len(idx_list) == 0:
                    return False
                ix0 = idx_list[0]
                if not (isinstance(ix0, dict) and ix0.get("kind") == "var"):
                    return False
                iname = str(ix0.get("name", ""))
                if iname not in valid_idx_syms:
                    return False
                used_syms.add(iname)
                return all(_ast_ok(ix) for ix in idx_list[1:])
            return _ast_ok(tgt) and all(_ast_ok(ix) for ix in idx_list)
        if k == "call":
            return all(_ast_ok(a) for a in (node.get("args") or []))
        return True

    if not _ast_ok(ov.get("eta_ast")):
        return None
    for east in (ov.get("extra_asts") or {}).values():
        if not _ast_ok(east):
            return None
    if len(used_syms) != 1:
        return None

    # Verify canonical column alignment: every observed entry in column j is item j + 1
    item_sym = next(iter(used_syms))
    item_t = pk["env"][item_sym][:, 0, :]  # [N, J]
    mask_t = pk["mask"][:, 0, :]           # [N, J]
    expected_cols = torch.arange(1, J_plate + 1, dtype=item_t.dtype, device=item_t.device).unsqueeze(0)
    if not bool(((item_t == expected_cols) | (~mask_t)).all().item()):
        return None

    # Verify no Layer 1 prior references any item-plated variable
    def _ast_has_plated(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        k = node.get("kind")
        if k == "var":
            return str(node.get("name", "")) in plated_u_vars
        if k == "index":
            return _ast_has_plated(node.get("target")) or any(_ast_has_plated(ix) for ix in (node.get("idx") or []))
        if k == "call":
            return any(_ast_has_plated(a) for a in (node.get("args") or []))
        return False

    for sc in eng.l1_cont:
        for ak in ("mean_ast", "sd_ast", "cov_ast", "corr_ast"):
            if _ast_has_plated(sc.get(ak)):
                return None

    return ov, pk, J_plate, item_psi_idx, global_psi_idx


def _compute_schur_vcov(
    eng: GLLVAMPyTorchEngine,
    neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    psi_hat: np.ndarray,
    phi_hat: np.ndarray,
    S_draws: int,
    rng: np.random.Generator,
    unit_obj_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    gh_x: Optional[torch.Tensor] = None,
    gh_w: Optional[torch.Tensor] = None,
    full_cov: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with compiled_kernels(False):
        return _compute_schur_vcov_impl(
            eng, neg_obj_fn, psi_hat, phi_hat, S_draws, rng,
            unit_obj_fn=unit_obj_fn, gh_x=gh_x, gh_w=gh_w, full_cov=full_cov,
        )


def _compute_schur_vcov_impl(
    eng: GLLVAMPyTorchEngine,
    neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    psi_hat: np.ndarray,
    phi_hat: np.ndarray,
    S_draws: int,
    rng: np.random.Generator,
    unit_obj_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    gh_x: Optional[torch.Tensor] = None,
    gh_w: Optional[torch.Tensor] = None,
    full_cov: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Exact block-diagonal Schur-complement (LRVB / profile) Hessian over outer parameters
    psi = (u, h) after profiling out per-unit variational parameters phi_i = (mu_i, vech(L_i)):
        H_schur = H_{psi,psi} - sum_{i=1}^N H_{psi,phi_i} H_{phi_i,phi_i}^{-1} H_{phi_i,psi}.

    Automatically selects the fastest exact path:
      1. Item-sliced + unit-chunked + BLAS GEMM (3x-6x faster, capped RAM) on certified
         rectangular item-plated 1D-GH models (IRT/GRM/MGRM).
      2. Generic unit-chunked + BLAS GEMM (capped RAM at arbitrary N) when `unit_obj_fn` is given.
      3. Monolithic + BLAS GEMM fallback for legacy custom Tier-2 `neg_obj_fn(psi, phi)`.
    """
    t0 = time.perf_counter()
    p = len(psi_hat)
    N, r = phi_hat.shape
    if p == 0:
        return np.zeros((S_draws, 0)), np.zeros((S_draws, 0)), {"se_method": "schur", "se_sec": 0.0}

    def _gemm_schur_accum(B_c: torch.Tensor, H_pp_inv_c: torch.Tensor) -> torch.Tensor:
        # B_c: [p, B, r], H_pp_inv_c: [B, r, r] -> exact [p, p] via BLAS GEMM
        B_flat = B_c.permute(1, 0, 2)  # [B, p, r]
        W_b = torch.bmm(B_flat, H_pp_inv_c)  # [B, p, r]
        B_n = B_flat.shape[0]
        W_2d = W_b.permute(0, 2, 1).reshape(B_n * r, p)
        B_2d = B_flat.permute(0, 2, 1).reshape(B_n * r, p)
        return W_2d.T @ B_2d

    def _prior_hess_psi(psi_t: torch.Tensor) -> torch.Tensor:
        H_pr = torch.zeros((p, p), dtype=torch.float64, device=eng.device)
        _, lp_u0, lp_h0 = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
        g_pr = torch.autograd.grad(-(lp_u0 + lp_h0), psi_t, create_graph=True, allow_unused=True)[0]
        if g_pr is not None:
            for m in range(p):
                rp = torch.autograd.grad(g_pr[m], psi_t, retain_graph=(m < p - 1), allow_unused=True)[0]
                if rp is not None:
                    H_pr[m] = rp.detach()
        return H_pr

    item_plan = (
        _detect_item_sliced_schur(eng)
        if (gh_x is not None and gh_w is not None and full_cov is not None)
        else None
    )

    min_eig_phi = float("inf")
    if item_plan is not None:
        ov, pk, J_plate, item_psi_idx, global_psi_idx = item_plan
        q_gh = int(gh_x.numel())
        # Cap B_mat_c <= 32 MB and full-chunk outcome tensor <= 1.5M elements
        chunk_n = max(
            256,
            min(
                N,
                int(4_000_000 // max(1, p * r)),
                int(1_500_000 // max(1, q_gh * J_plate)),
            ),
        )
        psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
        H_psi_total = _prior_hess_psi(psi_t)
        S_corr_total = torch.zeros((p, p), dtype=torch.float64, device=eng.device)
        gh_x_v = gh_x.view(1, -1, 1)
        gh_w_v = gh_w.view(1, -1, 1)

        for i0 in range(0, N, chunk_n):
            i1 = min(N, i0 + chunk_n)
            B_c = i1 - i0
            idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
            phi_c = torch.tensor(phi_hat[i0:i1], dtype=torch.float64, device=eng.device, requires_grad=True)
            p_e, _, _ = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
            mu_e, lsd_e, L_e = _unpack_phi(phi_c, eng.d_theta, bool(full_cov))
            u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w, unit_idx=idx)
            nll_c = -torch.where(eng.has_obs_unit[idx], u_elbo, torch.zeros_like(u_elbo)).sum()
            g_psi_c, g_phi_c = torch.autograd.grad(nll_c, (psi_t, phi_c), create_graph=True)

            H_pp = torch.zeros((B_c, r, r), dtype=torch.float64, device=eng.device)
            for k in range(r):
                gk = torch.autograd.grad(g_phi_c[:, k].sum(), phi_c, retain_graph=True, allow_unused=True)[0]
                if gk is not None:
                    H_pp[:, :, k] = gk.detach()
            H_pp = 0.5 * (H_pp + H_pp.transpose(1, 2))
            ev_p, evec_p = torch.linalg.eigh(H_pp)
            min_eig_phi = min(min_eig_phi, float(ev_p.min().item()))
            H_pp_inv = torch.einsum("nij,nj,nkj->nik", evec_p, 1.0 / torch.clamp(ev_p, min=1e-4), evec_p)

            B_mat_c = torch.zeros((p, B_c, r), dtype=torch.float64, device=eng.device)
            for ki, m in enumerate(global_psi_idx):
                rp, rph = torch.autograd.grad(
                    g_psi_c[m], (psi_t, phi_c), retain_graph=(ki + 1 < len(global_psi_idx)), allow_unused=True
                )
                if rp is not None:
                    H_psi_total[m] += rp.detach()
                if rph is not None:
                    B_mat_c[m] = rph.detach()
            del g_psi_c, g_phi_c, nll_c, u_elbo, p_e, mu_e, lsd_e, L_e

            # Item-sliced exact 2nd derivatives (1/J graph size per item!)
            p_e2, _, _ = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
            mu_e2, _, L_e2 = _unpack_phi(phi_c, eng.d_theta, bool(full_cov))
            z_col = mu_e2.unsqueeze(1) + L_e2.transpose(1, 2)
            z_basis = torch.cat([mu_e2.unsqueeze(1), z_col], dim=1)
            l1_tensors = eng._build_l1_cont_tensors(z_basis, p_e2, unit_idx=idx)
            obs_m = eng.has_obs_unit[idx]
            extra_asts = ov.get("extra_asts") if isinstance(ov.get("extra_asts"), dict) else {}

            for j in range(J_plate):
                m_list = item_psi_idx[j]
                if not m_list:
                    continue
                sub_j: Dict[str, torch.Tensor] = {}
                for k_env, v_env in pk["env"].items():
                    if isinstance(v_env, torch.Tensor) and v_env.ndim >= 3 and v_env.shape[0] == N:
                        sub_j[k_env] = v_env[i0:i1, :, j : j + 1]
                    else:
                        sub_j[k_env] = v_env
                for pname, pval in p_e2.items():
                    if pname not in pk["env"]:
                        sub_j[pname] = pval
                vmask_j = pk["mask"][i0:i1, :, j : j + 1]
                y_j = sub_j[ov["name"]]
                eta_b, extra_j = eng._eval_outcome_asts(pk, sub_j, l1_tensors, B_c)
                eta_m = eta_b[:, 0:1, :]
                eta_sd = torch.sqrt(((eta_b[:, 1:, :] - eta_m) ** 2).sum(dim=1, keepdim=True) + 1e-16)
                eta_gh = eta_m + eta_sd * gh_x_v
                ll_j = (outcome_loglik_safe(y_j, eta_gh, vmask_j, ov["dist"], ov["link"], extra_j) * gh_w_v).sum(dim=(1, 2))
                nll_j = -torch.where(obs_m, ll_j, torch.zeros_like(ll_j)).sum()
                g_j = torch.autograd.grad(nll_j, psi_t, create_graph=True, retain_graph=True)[0]
                for m in m_list:
                    rp, rph = torch.autograd.grad(g_j[m], (psi_t, phi_c), retain_graph=True, allow_unused=True)
                    if rp is not None:
                        H_psi_total[m] += rp.detach()
                    if rph is not None:
                        B_mat_c[m] = rph.detach()
                del g_j, nll_j, ll_j, eta_gh, eta_b, extra_j

            S_corr_total += _gemm_schur_accum(B_mat_c, H_pp_inv)
            del B_mat_c, H_pp, H_pp_inv, l1_tensors, p_e2

        H_schur = (0.5 * ((H_psi_total - S_corr_total) + (H_psi_total - S_corr_total).T)).cpu().numpy()

    elif unit_obj_fn is not None and (N * p * r > 4_000_000 or N * 15 * eng._max_r_ov > 1_500_000):
        chunk_n = max(
            128,
            min(
                N,
                int(4_000_000 // max(1, p * r)),
                int(1_500_000 // max(1, 15 * eng._max_r_ov)),
            ),
        )
        psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
        H_psi_total = _prior_hess_psi(psi_t)
        S_corr_total = torch.zeros((p, p), dtype=torch.float64, device=eng.device)

        for i0 in range(0, N, chunk_n):
            i1 = min(N, i0 + chunk_n)
            B_c = i1 - i0
            idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
            phi_c = torch.tensor(phi_hat[i0:i1], dtype=torch.float64, device=eng.device, requires_grad=True)
            nll_c = unit_obj_fn(psi_t, phi_c, idx)
            g_psi_c, g_phi_c = torch.autograd.grad(nll_c, (psi_t, phi_c), create_graph=True)

            H_pp = torch.zeros((B_c, r, r), dtype=torch.float64, device=eng.device)
            for k in range(r):
                gk = torch.autograd.grad(g_phi_c[:, k].sum(), phi_c, retain_graph=True, allow_unused=True)[0]
                if gk is not None:
                    H_pp[:, :, k] = gk.detach()
            H_pp = 0.5 * (H_pp + H_pp.transpose(1, 2))
            ev_p, evec_p = torch.linalg.eigh(H_pp)
            min_eig_phi = min(min_eig_phi, float(ev_p.min().item()))
            H_pp_inv = torch.einsum("nij,nj,nkj->nik", evec_p, 1.0 / torch.clamp(ev_p, min=1e-4), evec_p)

            B_mat_c = torch.zeros((p, B_c, r), dtype=torch.float64, device=eng.device)
            for m in range(p):
                rp, rph = torch.autograd.grad(
                    g_psi_c[m], (psi_t, phi_c), retain_graph=(m < p - 1), allow_unused=True
                )
                if rp is not None:
                    H_psi_total[m] += rp.detach()
                if rph is not None:
                    B_mat_c[m] = rph.detach()

            S_corr_total += _gemm_schur_accum(B_mat_c, H_pp_inv)
            del B_mat_c, H_pp, H_pp_inv, g_psi_c, g_phi_c, nll_c

        H_schur = (0.5 * ((H_psi_total - S_corr_total) + (H_psi_total - S_corr_total).T)).cpu().numpy()

    else:
        psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
        phi_t = torch.tensor(phi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)

        nll = neg_obj_fn(psi_t, phi_t)
        g_psi, g_phi = torch.autograd.grad(nll, (psi_t, phi_t), create_graph=True)

        H_pp = torch.zeros((N, r, r), dtype=torch.float64, device=eng.device)
        for k in range(r):
            gk = torch.autograd.grad(g_phi[:, k].sum(), phi_t, retain_graph=True, allow_unused=True)[0]
            if gk is not None:
                H_pp[:, :, k] = gk.detach()
        H_pp = 0.5 * (H_pp + H_pp.transpose(1, 2))
        ev_p, evec_p = torch.linalg.eigh(H_pp)
        min_eig_phi = float(ev_p.min().item())
        H_pp_inv = torch.einsum("nij,nj,nkj->nik", evec_p, 1.0 / torch.clamp(ev_p, min=1e-4), evec_p)

        H_psi_psi = torch.zeros((p, p), dtype=torch.float64, device=eng.device)
        B_mat = torch.zeros((p, N, r), dtype=torch.float64, device=eng.device)
        for m in range(p):
            is_last = (m == p - 1)
            row_psi, row_phi = torch.autograd.grad(
                g_psi[m], (psi_t, phi_t), retain_graph=(not is_last), allow_unused=True
            )
            if row_psi is not None:
                H_psi_psi[m] = row_psi.detach()
            if row_phi is not None:
                B_mat[m] = row_phi.detach()

        S_corr = _gemm_schur_accum(B_mat, H_pp_inv)
        H_schur = (0.5 * ((H_psi_psi - S_corr) + (H_psi_psi - S_corr).T)).cpu().numpy()

    L_perm, perm, _, damp = rcm_cholesky(H_schur, return_info=True)
    draws_psi = sample_from_rcm_cholesky(L_perm, perm, psi_hat, S_draws, rng)
    draws_u = draws_psi[:, : eng.q_u]
    draws_h = draws_psi[:, eng.q_u :]
    meta = {
        "se_method": "schur",
        "se_sec": time.perf_counter() - t0,
        "schur_damping": float(damp),
        "schur_min_eig_phi": float(min_eig_phi),
        "schur_item_sliced": bool(item_plan is not None),
    }
    return draws_u, draws_h, meta


def _solve_vi_core(
    eng: GLLVAMPyTorchEngine,
    method: str = "iwvi",
    K: int = 16,
    batch: int = 500,
    steps: int = 600,
    lr: float = 0.04,
    S_draws: int = 1000,
    seed: int = 1,
    cov: str = "auto",
    se: str = "auto",
    polish: int = 40,
    pretrain_dtype: str = "auto",
    **_: Any,
) -> FitResult:
    if eng.d_theta <= 0:
        raise ValueError(f"{method}() requires continuous Layer 1 latents (d_theta > 0); use cvb().")
    if eng.C_classes > 1:
        raise ValueError(f"{method}() does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use cvb().")

    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))
    pt_dtype = _resolve_pretrain_dtype(pretrain_dtype, eng.device)

    full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
    r_phi = _phi_dim(eng.d_theta, full_cov)
    p_psi = eng.q_u + eng.dim_h

    u_init, h_init = eng._smart_init()
    u_param = torch.tensor(u_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.q_u > 0))
    h_param = torch.tensor(h_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.dim_h > 0))
    phi_init_np = np.zeros((eng.n_units, r_phi), dtype=np.float64)
    phi_init_np[:, eng.d_theta : 2 * eng.d_theta] = -0.3
    phi_param = torch.tensor(phi_init_np, dtype=pt_dtype, device=eng.device, requires_grad=True)

    opt_params = [phi_param] + ([u_param] if eng.q_u > 0 else []) + ([h_param] if eng.dim_h > 0 else [])
    opt = torch.optim.Adam(opt_params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

    obs_units = torch.nonzero(eng.has_obs_unit, as_tuple=False).squeeze(-1)
    n_active = int(obs_units.numel())
    # Enable minibatching for iwvi() whenever batch < N, and automatically for large-N gva()
    use_mb = (int(batch) > 0) and (int(batch) < n_active) and (method == "iwvi" or n_active > 2000)
    K_mc = max(1, int(K))
    use_iw_bound = (method == "iwvi") and (K_mc > 1)
    recent_elbo: List[float] = []

    for _ in range(int(steps)):
        opt.zero_grad()
        param_env, lp_u, lp_h = eng._unpack_env(u_param, h_param)
        if use_mb:
            perm_b = torch.randperm(n_active, generator=gen, device=eng.device)[: int(batch)]
            b_idx = obs_units[perm_b]
            scale_n = float(n_active) / float(len(b_idx))
        else:
            b_idx = obs_units if n_active < eng.n_units else None
            scale_n = 1.0

        phi_b = phi_param[b_idx] if b_idx is not None else phi_param
        if phi_b.dtype != torch.float64:
            phi_b = phi_b.to(torch.float64)
        mu_b, lsd_b, L_b = _unpack_phi(phi_b, eng.d_theta, full_cov)

        eps = torch.randn((mu_b.shape[0], K_mc, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
        z_s = mu_b.unsqueeze(1) + torch.einsum("nij,nkj->nki", L_b, eps)
        lj = eng._unit_log_joint_cont(z_s, param_env, unit_idx=b_idx)
        if use_iw_bound:
            log_q = -0.5 * (eps**2).sum(dim=2) - lsd_b.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
            iw = torch.logsumexp(lj - log_q, dim=1) - math.log(float(K_mc))
            unit_obj = iw.sum() * scale_n
        else:
            ent_i = 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_b.sum(dim=1)
            unit_obj = (lj.mean(dim=1) + ent_i).sum() * scale_n

        elbo = unit_obj + lp_u + lp_h
        (-elbo).backward()
        torch.nn.utils.clip_grad_norm_(opt_params, max_norm=20.0)
        opt.step()
        sched.step()
        recent_elbo.append(float(elbo.item()))

    # iwvi(K > 1) logsumexp over fixed small-K particles collapses q_i onto 1 particle if polished;
    # default se="auto" uses Schur for linear ELBO (gva / iwvi(K=1)) and QMC marginal Hessian for iwvi(K>1).
    use_schur = (se == "schur") or (
        se == "auto" and (not use_iw_bound) and eng.d_theta <= 6 and (eng.n_units * r_phi) <= 25000 and p_psi <= 300
    )
    use_qmc_se = (not use_schur) and use_iw_bound and str(se).lower() in ("auto", "marginal", "qmc")

    # Allocate dense CRN eps_h ONLY when actually needed (skip on QMC branch to save RAM at large N)
    K_eval = max(32 if not use_iw_bound else 16, K_mc)
    eps_h = (
        None
        if use_qmc_se
        else torch.randn((eng.n_units, K_eval, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
    )

    def neg_crn_obj(psi_t: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, lp_u_e, lp_h_e = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_t, eng.d_theta, full_cov)
        z_e = mu_e.unsqueeze(1) + torch.einsum("nij,nkj->nki", L_e, eps_h)
        lj_e = eng._unit_log_joint_cont(z_e, p_e)
        if use_iw_bound:
            lq_e = -0.5 * (eps_h**2).sum(dim=2) - lsd_e.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
            u_e = torch.logsumexp(lj_e - lq_e, dim=1) - math.log(float(K_eval))
        else:
            u_e = lj_e.mean(dim=1) + 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_e.sum(dim=1)
        obj_e = torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e
        return -obj_e

    u_hat = u_param.detach().cpu().numpy()
    h_hat = h_param.detach().cpu().numpy()
    psi_hat = np.concatenate([u_hat, h_hat])
    phi_hat = phi_param.detach().to(torch.float64).cpu().numpy()

    # Fixed-CRN L-BFGS-B polish drives grad_phi -> 0 for linear-ELBO Schur/LRVB covariance
    if use_schur and (not use_iw_bound) and int(polish) > 0:
        x_start = np.concatenate([psi_hat, phi_hat.reshape(-1)])

        def fg_polish(x_vec: np.ndarray):
            psi_v = torch.tensor(x_vec[:p_psi], dtype=torch.float64, device=eng.device, requires_grad=True)
            phi_v = torch.tensor(x_vec[p_psi:].reshape(eng.n_units, r_phi), dtype=torch.float64, device=eng.device, requires_grad=True)
            loss = neg_crn_obj(psi_v, phi_v)
            gp, gph = torch.autograd.grad(loss, (psi_v, phi_v))
            g_all = np.concatenate([gp.detach().cpu().numpy(), gph.detach().cpu().numpy().reshape(-1)])
            return float(loss.item()), g_all

        r_pol = optimize.minimize(
            fg_polish, x_start, method="L-BFGS-B", jac=True,
            options={"maxiter": int(polish), "ftol": 1e-10, "gtol": 1e-5},
        )
        if np.all(np.isfinite(r_pol.x)):
            psi_hat = r_pol.x[:p_psi].copy()
            phi_hat = r_pol.x[p_psi:].reshape(eng.n_units, r_phi).copy()
            u_hat = psi_hat[: eng.q_u]
            h_hat = psi_hat[eng.q_u :]

    with torch.no_grad():
        psi_det_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device)
        phi_det_t = torch.tensor(phi_hat, dtype=torch.float64, device=eng.device)
        final_elbo = float(recent_elbo[-1]) if use_qmc_se else float((-neg_crn_obj(psi_det_t, phi_det_t)).item())
        mu_det, lsd_det, L_det = _unpack_phi(phi_det_t, eng.d_theta, full_cov)

    def neg_crn_unit_chunk(psi_t: torch.Tensor, phi_c: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, _, _ = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_c, eng.d_theta, full_cov)
        eps_c = eps_h[idx]
        z_e = mu_e.unsqueeze(1) + torch.einsum("nij,nkj->nki", L_e, eps_c)
        lj_e = eng._unit_log_joint_cont(z_e, p_e, unit_idx=idx)
        if use_iw_bound:
            lq_e = -0.5 * (eps_c**2).sum(dim=2) - lsd_e.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
            u_e = torch.logsumexp(lj_e - lq_e, dim=1) - math.log(float(K_eval))
        else:
            u_e = lj_e.mean(dim=1) + 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_e.sum(dim=1)
        return -torch.where(eng.has_obs_unit[idx], u_e, torch.zeros_like(u_e)).sum()

    se_meta: Dict[str, Any] = {}
    if use_schur and p_psi > 0:
        draws_u, draws_h, se_meta = _compute_schur_vcov(
            eng, neg_crn_obj, psi_hat, phi_hat, S_draws, rng, unit_obj_fn=neg_crn_unit_chunk
        )
        n_col_used = eng.n_colors
    elif use_iw_bound and str(se).lower() in ("auto", "marginal", "qmc"):
        # High-precision QMC/Sobol importance-weighted marginal Hessian SE (with frozen proposal q*)
        K_qmc = max(64, 4 * K_mc)
        if K_qmc % 2 == 1:
            K_qmc += 1
        eps_qmc = _sobol_normal_particles(K_qmc, eng.d_theta, int(seed), eng.device)  # [K_qmc, d]
        log_phi_qmc = -0.5 * (eps_qmc ** 2).sum(dim=1) - 0.5 * eng.d_theta * _LOG_2PI  # [K_qmc]
        log_K_qmc = math.log(float(K_qmc))
        elem_budget = 1_500_000
        chunk_n = max(128, int(elem_budget // max(1, K_qmc * eng._max_r_ov)))
        use_chunks_qmc = (eng.n_units * K_qmc * eng._max_r_ov > elem_budget) and (eng.n_units > 128)

        def _eval_qmc_is_val_grad(psi_np: np.ndarray, need_grad: bool = True) -> Tuple[float, Optional[np.ndarray]]:
            if not use_chunks_qmc:
                psi_t = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
                p_e, lp_u_e, lp_h_e = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
                z_e = mu_det.unsqueeze(1) + torch.einsum("nij,kj->nki", L_det, eps_qmc)
                lj_e = eng._unit_log_joint_cont(z_e, p_e)
                lq_e = log_phi_qmc.unsqueeze(0) - lsd_det.sum(dim=1, keepdim=True)
                u_e = torch.logsumexp(lj_e - lq_e, dim=1) - log_K_qmc
                neg = -(torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e)
                if not need_grad:
                    return float(neg.item()), None
                if not bool(torch.isfinite(neg).item()):
                    return 1e30, np.zeros_like(psi_np)
                g = torch.autograd.grad(neg, psi_t, allow_unused=True)[0]
                g_np = np.zeros_like(psi_np) if g is None else g.detach().cpu().numpy().astype(np.float64, copy=False)
                if not np.all(np.isfinite(g_np)):
                    return 1e30, np.zeros_like(psi_np)
                return float(neg.item()), g_np

            g_acc = np.zeros(p_psi, dtype=np.float64)
            psi_p = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
            _, lp_u0, lp_h0 = eng._unpack_env(psi_p[: eng.q_u], psi_p[eng.q_u :])
            neg_pr = -(lp_u0 + lp_h0)
            tot = float(neg_pr.item())
            if need_grad and p_psi > 0:
                gp0 = torch.autograd.grad(neg_pr, psi_p, allow_unused=True)[0]
                if gp0 is not None:
                    g_acc += gp0.detach().cpu().numpy()
            for i0 in range(0, eng.n_units, chunk_n):
                i1 = min(eng.n_units, i0 + chunk_n)
                idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
                psi_c = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
                p_e, _, _ = eng._unpack_env(psi_c[: eng.q_u], psi_c[eng.q_u :])
                z_e = mu_det[i0:i1].unsqueeze(1) + torch.einsum("nij,kj->nki", L_det[i0:i1], eps_qmc)
                lj_e = eng._unit_log_joint_cont(z_e, p_e, unit_idx=idx)
                lq_e = log_phi_qmc.unsqueeze(0) - lsd_det[i0:i1].sum(dim=1, keepdim=True)
                u_e = torch.logsumexp(lj_e - lq_e, dim=1) - log_K_qmc
                loss_c = -torch.where(eng.has_obs_unit[idx], u_e, torch.zeros_like(u_e)).sum()
                tot += float(loss_c.item())
                if need_grad and p_psi > 0:
                    gc = torch.autograd.grad(loss_c, psi_c, allow_unused=True)[0]
                    if gc is not None:
                        g_acc += gc.detach().cpu().numpy()
            if not need_grad:
                return tot, None
            if not (np.isfinite(tot) and np.all(np.isfinite(g_acc))):
                return 1e30, np.zeros_like(psi_np)
            return tot, g_acc

        # Frozen-proposal L-BFGS-B outer polish on psi=(u, h) removes Adam jitter without particle collapse
        if p_psi > 0 and int(polish) > 0:
            r_qmc = optimize.minimize(
                lambda pv: _eval_qmc_is_val_grad(pv, need_grad=True),
                psi_hat, method="L-BFGS-B", jac=True,
                options={"maxiter": min(40, int(polish)), "ftol": 1e-10, "gtol": 1e-5},
            )
            if np.all(np.isfinite(r_qmc.x)):
                psi_hat = r_qmc.x.copy()
                u_hat = psi_hat[: eng.q_u]
                h_hat = psi_hat[eng.q_u :]
                final_elbo = -float(r_qmc.fun)

        c_rows, c_cols, c_groups = eng.hess_rows, eng.hess_cols, eng.color_groups
        n_col_used = len(c_groups)
        se_meta = {"se_method": "qmc_marginal_hess", "K_qmc": int(K_qmc), "n_colors_cond": n_col_used}

        if eng.q_u > 0:
            def grad_u_qmc(u_vec: np.ndarray) -> np.ndarray:
                pv = np.concatenate([u_vec, h_hat])
                _, g_all = _eval_qmc_is_val_grad(pv, need_grad=True)
                return np.zeros(eng.q_u) if g_all is None else g_all[: eng.q_u]

            H_u = eval_colored_hessian(grad_u_qmc, u_hat, c_rows, c_cols, c_groups)
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)

        if eng.dim_h > 0:
            def grad_h_qmc(h_vec: np.ndarray) -> np.ndarray:
                pv = np.concatenate([u_hat, h_vec])
                _, g_all = _eval_qmc_is_val_grad(pv, need_grad=True)
                return np.zeros(eng.dim_h) if g_all is None else g_all[eng.q_u :]

            g0_h = grad_h_qmc(h_hat)
            H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
            eps_fd = 1e-4
            for i in range(eng.dim_h):
                dh = np.zeros(eng.dim_h)
                dh[i] = eps_fd
                H_h[:, i] = (grad_h_qmc(h_hat + dh) - g0_h) / eps_fd
            H_h = 0.5 * (H_h + H_h.T)
            Lh_perm, ph_perm, _ = rcm_cholesky(H_h)
            draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
        else:
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)
    else:
        z_h_fixed = mu_det.unsqueeze(1) + torch.einsum("nij,nkj->nki", L_det, eps_h)
        lq_h_fixed = -0.5 * (eps_h**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
        # Only linear ELBO decouples items at fixed z; iwvi(K>1)'s logsumexp couples items via weights
        if not use_iw_bound:
            c_rows, c_cols, c_groups = _vi_cond_coloring(eng)
        else:
            c_rows, c_cols, c_groups = eng.hess_rows, eng.hess_cols, eng.color_groups
        n_col_used = len(c_groups)
        se_meta = {"se_method": "cond_hess", "n_colors_cond": n_col_used}

        if eng.q_u > 0:
            h_det_t = torch.tensor(h_hat, dtype=torch.float64, device=eng.device)

            def grad_u_vi(u_vec: np.ndarray) -> np.ndarray:
                ut = torch.as_tensor(u_vec, dtype=torch.float64, device=eng.device).clone().requires_grad_(True)
                p_e, lp_u_e, lp_h_e = eng._unpack_env(ut, h_det_t)
                lj_e = eng._unit_log_joint_cont(z_h_fixed, p_e)
                u_e = (torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(eps_h.shape[1]))) if use_iw_bound else lj_e.mean(dim=1)
                obj_e = torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e
                g = torch.autograd.grad(-obj_e, ut, allow_unused=True)[0]
                return np.zeros(eng.q_u) if g is None else g.detach().cpu().numpy()

            H_u = eval_colored_hessian(grad_u_vi, u_hat, c_rows, c_cols, c_groups)
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)

        if eng.dim_h > 0:
            u_det_t = torch.tensor(u_hat, dtype=torch.float64, device=eng.device)

            def grad_h_vi(h_vec: np.ndarray) -> np.ndarray:
                ht = torch.as_tensor(h_vec, dtype=torch.float64, device=eng.device).clone().requires_grad_(True)
                p_e, lp_u_e, lp_h_e = eng._unpack_env(u_det_t, ht)
                lj_e = eng._unit_log_joint_cont(z_h_fixed, p_e)
                u_e = (torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(eps_h.shape[1]))) if use_iw_bound else lj_e.mean(dim=1)
                obj_e = torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e
                g = torch.autograd.grad(-obj_e, ht, allow_unused=True)[0]
                return np.zeros(eng.dim_h) if g is None else g.detach().cpu().numpy()

            g0_h = grad_h_vi(h_hat)
            H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
            eps_fd = 1e-4
            for i in range(eng.dim_h):
                dh = np.zeros(eng.dim_h)
                dh[i] = eps_fd
                H_h[:, i] = (grad_h_vi(h_hat + dh) - g0_h) / eps_fd
            H_h = 0.5 * (H_h + H_h.T)
            Lh_perm, ph_perm, _ = rcm_cholesky(H_h)
            draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
        else:
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
    vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    unit_mean, unit_sd = _vi_unit_scores(
        eng, mu_det, L_det,
        torch.tensor(u_hat, dtype=torch.float64, device=eng.device),
        torch.tensor(h_hat, dtype=torch.float64, device=eng.device),
    )

    w_len = min(40, len(recent_elbo) // 4)
    conv_ok = bool(np.isfinite(final_elbo))
    if w_len >= 5 and conv_ok:
        prev_m = float(np.mean(recent_elbo[-2 * w_len : -w_len]))
        curr_m = float(np.mean(recent_elbo[-w_len:]))
        rel_chg = abs(curr_m - prev_m) / max(abs(curr_m), 1.0)
        conv_ok = bool(np.isfinite(rel_chg) and rel_chg < 0.05)

    return _make_fit_result(
        par_names=eng.par_names,
        estimate=est,
        sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
        vcov=vc,
        draws=draws_nat,
        log_evidence=final_elbo,
        converged=conv_ok,
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics={
            "method": method,
            "rule": "mc",
            "objective": "iwvi" if use_iw_bound else "elbo",
            "optimizer": "adam",
            "K": int(K_mc),
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": int(n_col_used),
            "cov_type": "full" if full_cov else "diag",
            "outer_method": method,
            "pareto_k_h": None,
            "steps": int(steps),
            "pretrain_dtype": "float32" if pt_dtype == torch.float32 else "float64",
            **se_meta,
        },
    )


def _solve_iwvi_gh(
    eng: GLLVAMPyTorchEngine,
    points: Optional[int] = None,
    gh_points: Optional[int] = None,
    steps: int = 200,
    maxiter: Optional[int] = None,
    S_draws: int = 1000,
    seed: int = 1,
    cov: str = "auto",
    **_: Any,
) -> FitResult:
    """
    Variational-Anchored Importance-Weighted Gauss-Hermite VI (d_theta <= 3).

    Two-stage design that eliminates finite-quadrature gaming:
      1. Stage 1 (Jensen-protected proposal anchor): maximizes the exact product-GH
         variational ELBO E_q[log p(y, z | u, h)] + H(q) jointly over (u, h, mu_i, L_i)
         with full-Cholesky q(z_i). Because expectation sits outside log, Jensen's
         inequality holds strictly and (mu_i, L_i) cannot game quadrature weights.
      2. Stage 2 (Detached GH importance-weighted refinement): freezes/anchors the
         Gaussian proposal q(z_i) and maximizes the Q^d-point importance-weighted
         marginal log-posterior log sum_q w_q p(y_i, z_iq | u, h) / q(z_iq) over
         (u, h) ONLY, with up to 2 outer posterior-moment re-anchorings.
    """
    if eng.d_theta <= 0:
        raise ValueError("iwvi(rule='gh') requires continuous Layer 1 latents (d_theta > 0); use cvb().")
    if eng.C_classes > 1:
        raise ValueError(f"iwvi(rule='gh') does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use cvb().")
    if eng.d_theta > 3:
        raise ValueError(f"iwvi(K > 1, rule='gh') requires d_theta <= 3 (got {eng.d_theta}); use iwvi(rule='mc') or gvaq().")

    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    d = eng.d_theta
    full_cov = (cov == "full") or (cov == "auto" and 1 < d <= 3)
    r_phi = _phi_dim(d, full_cov)
    p_psi = eng.q_u + eng.dim_h

    n_gh_q = int(points if points is not None else (gh_points if gh_points is not None else eng.n_gh))
    Z_np, lw_np = gh_grid_nd(d, max(5, n_gh_q))
    Z_gh_t = torch.as_tensor(Z_np, dtype=torch.float64, device=eng.device)
    lw_raw = torch.as_tensor(lw_np, dtype=torch.float64, device=eng.device)
    lw_gh_t = lw_raw - torch.logsumexp(lw_raw, dim=0)
    w_gh_t = torch.exp(lw_gh_t)
    log_phi_gh_t = -0.5 * (Z_gh_t ** 2).sum(dim=1) - 0.5 * d * _LOG_2PI
    q_tot = int(Z_gh_t.shape[0])
    elem_budget = 1_500_000
    chunk_n = max(128, int(elem_budget // max(1, q_tot * eng._max_r_ov)))
    use_chunks = (eng.n_units * q_tot * eng._max_r_ov > elem_budget) and (eng.n_units > 128)
    ent_const = 0.5 * float(d) * (1.0 + _LOG_2PI)

    # --- Stage 1: Jensen-protected product-GH ELBO anchor over (psi, phi) ---
    u_init, h_init = eng._smart_init()
    phi_init = np.zeros((eng.n_units, r_phi), dtype=np.float64)
    phi_init[:, d : 2 * d] = -0.35
    x0 = np.concatenate([u_init.astype(np.float64), h_init.astype(np.float64), phi_init.reshape(-1)])
    stage1_maxiter = int(maxiter) if (maxiter is not None and int(maxiter) > 0) else max(80, min(400, int(steps)))

    def _fg_elbo(x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        psi_np = x_vec[:p_psi]
        phi_np = x_vec[p_psi:].reshape(eng.n_units, r_phi)
        if not use_chunks:
            psi_v = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=True)
            phi_v = torch.tensor(phi_np, dtype=torch.float64, device=eng.device, requires_grad=True)
            p_e, lp_u_e, lp_h_e = eng._unpack_env(psi_v[: eng.q_u], psi_v[eng.q_u :])
            mu_e, lsd_e, L_e = _unpack_phi(phi_v, d, full_cov)
            z_s = mu_e.unsqueeze(1) + torch.einsum("nij,qj->nqi", L_e, Z_gh_t)
            lj = eng._unit_log_joint_cont(z_s, p_e)
            u_elbo = (w_gh_t.unsqueeze(0) * lj).sum(dim=1) + ent_const + lsd_e.sum(dim=1)
            neg = -(torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u_e + lp_h_e)
            if not bool(torch.isfinite(neg).item()):
                return 1e30, np.zeros_like(x_vec)
            gp, gph = torch.autograd.grad(neg, (psi_v, phi_v), allow_unused=True)
            gp_np = np.zeros(p_psi, dtype=np.float64) if gp is None else gp.detach().cpu().numpy()
            gph_np = np.zeros_like(phi_np) if gph is None else gph.detach().cpu().numpy()
            g_all = np.concatenate([gp_np, gph_np.reshape(-1)])
            if not np.all(np.isfinite(g_all)):
                return 1e30, np.zeros_like(x_vec)
            return float(neg.item()), g_all

        g_psi_acc = np.zeros(p_psi, dtype=np.float64)
        g_phi_acc = np.zeros((eng.n_units, r_phi), dtype=np.float64)
        psi_p = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=True)
        _, lp_u0, lp_h0 = eng._unpack_env(psi_p[: eng.q_u], psi_p[eng.q_u :])
        neg_pr = -(lp_u0 + lp_h0)
        tot = float(neg_pr.item())
        if p_psi > 0:
            gp0 = torch.autograd.grad(neg_pr, psi_p, allow_unused=True)[0]
            if gp0 is not None:
                g_psi_acc += gp0.detach().cpu().numpy()
        for i0 in range(0, eng.n_units, chunk_n):
            i1 = min(eng.n_units, i0 + chunk_n)
            idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
            psi_c = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=True)
            phi_c = torch.tensor(phi_np[i0:i1], dtype=torch.float64, device=eng.device, requires_grad=True)
            p_e, _, _ = eng._unpack_env(psi_c[: eng.q_u], psi_c[eng.q_u :])
            mu_e, lsd_e, L_e = _unpack_phi(phi_c, d, full_cov)
            z_s = mu_e.unsqueeze(1) + torch.einsum("nij,qj->nqi", L_e, Z_gh_t)
            lj = eng._unit_log_joint_cont(z_s, p_e, unit_idx=idx)
            u_elbo = (w_gh_t.unsqueeze(0) * lj).sum(dim=1) + ent_const + lsd_e.sum(dim=1)
            loss_c = -torch.where(eng.has_obs_unit[idx], u_elbo, torch.zeros_like(u_elbo)).sum()
            tot += float(loss_c.item())
            gp_c, gph_c = torch.autograd.grad(loss_c, (psi_c, phi_c), allow_unused=True)
            if gp_c is not None:
                g_psi_acc += gp_c.detach().cpu().numpy()
            if gph_c is not None:
                g_phi_acc[i0:i1] = gph_c.detach().cpu().numpy()
        g_all = np.concatenate([g_psi_acc, g_phi_acc.reshape(-1)])
        if not (np.isfinite(tot) and np.all(np.isfinite(g_all))):
            return 1e30, np.zeros_like(x_vec)
        return tot, g_all

    res_stage1 = optimize.minimize(
        _fg_elbo, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": stage1_maxiter, "ftol": 1e-10, "gtol": 1e-4, "maxcor": 20},
    )
    psi_hat = res_stage1.x[:p_psi].copy()
    phi_stage1 = torch.tensor(
        res_stage1.x[p_psi:].reshape(eng.n_units, r_phi), dtype=torch.float64, device=eng.device
    )
    with torch.no_grad():
        mu_anc, lsd_anc, L_anc = _unpack_phi(phi_stage1, d, full_cov)
        mu_anc = mu_anc.detach()
        lsd_anc = lsd_anc.detach()
        L_anc = L_anc.detach()

    # --- Stage 2: Detached GH Importance-Weighted marginal optimization over psi = (u, h) ---
    def _eval_is_gh_val_grad(
        psi_np: np.ndarray,
        mu_a: torch.Tensor,
        lsd_a: torch.Tensor,
        L_a: torch.Tensor,
        need_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:
        if not use_chunks:
            psi_t = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
            p_e, lp_u_e, lp_h_e = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
            z_s = mu_a.unsqueeze(1) + torch.einsum("nij,qj->nqi", L_a, Z_gh_t)
            lj = eng._unit_log_joint_cont(z_s, p_e)
            log_q = log_phi_gh_t.unsqueeze(0) - lsd_a.sum(dim=1, keepdim=True)
            u_is = torch.logsumexp(lw_gh_t.unsqueeze(0) + lj - log_q, dim=1)
            neg = -(torch.where(eng.has_obs_unit, u_is, torch.zeros_like(u_is)).sum() + lp_u_e + lp_h_e)
            if not need_grad:
                return float(neg.item()), None
            if not bool(torch.isfinite(neg).item()):
                return 1e30, np.zeros_like(psi_np)
            g = torch.autograd.grad(neg, psi_t, allow_unused=True)[0]
            g_np = np.zeros_like(psi_np) if g is None else g.detach().cpu().numpy().astype(np.float64, copy=False)
            if not np.all(np.isfinite(g_np)):
                return 1e30, np.zeros_like(psi_np)
            return float(neg.item()), g_np

        g_acc = np.zeros(p_psi, dtype=np.float64)
        psi_p = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
        _, lp_u0, lp_h0 = eng._unpack_env(psi_p[: eng.q_u], psi_p[eng.q_u :])
        neg_pr = -(lp_u0 + lp_h0)
        tot = float(neg_pr.item())
        if need_grad and p_psi > 0:
            gp0 = torch.autograd.grad(neg_pr, psi_p, allow_unused=True)[0]
            if gp0 is not None:
                g_acc += gp0.detach().cpu().numpy()
        for i0 in range(0, eng.n_units, chunk_n):
            i1 = min(eng.n_units, i0 + chunk_n)
            idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
            psi_c = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
            p_e, _, _ = eng._unpack_env(psi_c[: eng.q_u], psi_c[eng.q_u :])
            z_s = mu_a[i0:i1].unsqueeze(1) + torch.einsum("nij,qj->nqi", L_a[i0:i1], Z_gh_t)
            lj = eng._unit_log_joint_cont(z_s, p_e, unit_idx=idx)
            log_q = log_phi_gh_t.unsqueeze(0) - lsd_a[i0:i1].sum(dim=1, keepdim=True)
            u_is = torch.logsumexp(lw_gh_t.unsqueeze(0) + lj - log_q, dim=1)
            loss_c = -torch.where(eng.has_obs_unit[idx], u_is, torch.zeros_like(u_is)).sum()
            tot += float(loss_c.item())
            if need_grad and p_psi > 0:
                gc = torch.autograd.grad(loss_c, psi_c, allow_unused=True)[0]
                if gc is not None:
                    g_acc += gc.detach().cpu().numpy()
        if not need_grad:
            return tot, None
        if not (np.isfinite(tot) and np.all(np.isfinite(g_acc))):
            return 1e30, np.zeros_like(psi_np)
        return tot, g_acc

    def _reanchor_from_gh(
        psi_np: np.ndarray,
        mu_a: torch.Tensor,
        lsd_a: torch.Tensor,
        L_a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-center and re-scale proposal (mu, L) to exact GH importance-weighted moments."""
        with torch.no_grad():
            psi_t = torch.tensor(psi_np, dtype=torch.float64, device=eng.device)
            p_e, _, _ = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
            mu_out = mu_a.clone()
            L_out = L_a.clone()
            lsd_out = lsd_a.clone()
            eye_d = torch.eye(d, dtype=torch.float64, device=eng.device).unsqueeze(0)
            step_c = chunk_n if use_chunks else eng.n_units
            for i0 in range(0, eng.n_units, step_c):
                i1 = min(eng.n_units, i0 + step_c)
                idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device) if use_chunks else None
                z_s = mu_a[i0:i1].unsqueeze(1) + torch.einsum("nij,qj->nqi", L_a[i0:i1], Z_gh_t)
                lj = eng._unit_log_joint_cont(z_s, p_e, unit_idx=idx)
                log_q = log_phi_gh_t.unsqueeze(0) - lsd_a[i0:i1].sum(dim=1, keepdim=True)
                w_p = torch.softmax(lw_gh_t.unsqueeze(0) + lj - log_q, dim=1)
                m_c = torch.einsum("nq,nqd->nd", w_p, z_s)
                diff = z_s - m_c.unsqueeze(1)
                if full_cov:
                    cov_c = torch.einsum("nq,nqi,nqj->nij", w_p, diff, diff) + 1e-4 * eye_d
                    cov_c = 0.5 * (cov_c + cov_c.transpose(1, 2))
                    try:
                        L_c = torch.linalg.cholesky(cov_c)
                    except RuntimeError:
                        sd_c = torch.sqrt(torch.diagonal(cov_c, dim1=1, dim2=2).clamp(min=2.5e-3, max=9.0))
                        L_c = torch.diag_embed(sd_c)
                    diag_c = torch.diagonal(L_c, dim1=1, dim2=2).clamp(min=0.05, max=3.0)
                    lsd_c = torch.log(diag_c)
                else:
                    var_c = torch.einsum("nq,nqd->nd", w_p, diff ** 2).clamp(min=2.5e-3, max=9.0)
                    sd_c = torch.sqrt(var_c)
                    L_c = torch.diag_embed(sd_c)
                    lsd_c = torch.log(sd_c)
                mask_u = eng.has_obs_unit[i0:i1]
                mu_out[i0:i1] = torch.where(mask_u.unsqueeze(1), m_c, mu_a[i0:i1])
                L_out[i0:i1] = torch.where(mask_u.view(-1, 1, 1), L_c, L_a[i0:i1])
                lsd_out[i0:i1] = torch.where(mask_u.unsqueeze(1), lsd_c, lsd_a[i0:i1])
            return mu_out, lsd_out, L_out

    n_reanchor = 0
    stage2_nit = 0
    res_opt = res_stage1
    if p_psi > 0:
        for pass_idx in range(3):
            psi_prev = psi_hat.copy()
            res_opt = optimize.minimize(
                lambda pv: _eval_is_gh_val_grad(pv, mu_anc, lsd_anc, L_anc, need_grad=True),
                psi_hat, method="L-BFGS-B", jac=True,
                options={"maxiter": max(60, min(200, int(steps))), "ftol": 1e-11, "gtol": 1e-5, "maxcor": 20},
            )
            psi_hat = res_opt.x.copy()
            stage2_nit += int(getattr(res_opt, "nit", 0))
            if pass_idx < 2 and float(np.max(np.abs(psi_hat - psi_prev))) > 1e-3:
                mu_anc, lsd_anc, L_anc = _reanchor_from_gh(psi_hat, mu_anc, lsd_anc, L_anc)
                n_reanchor += 1
            else:
                break
        final_elbo = -float(res_opt.fun)
    else:
        val0, _ = _eval_is_gh_val_grad(psi_hat, mu_anc, lsd_anc, L_anc, need_grad=False)
        final_elbo = -float(val0)

    u_hat = psi_hat[: eng.q_u].copy()
    h_hat = psi_hat[eng.q_u :].copy()

    # --- Stage 3: Exact marginal Hessian w.r.t. (u, h) on anchored GH importance integral ---
    if eng.q_u > 0:
        def grad_u_gh(u_vec: np.ndarray) -> np.ndarray:
            pv = np.concatenate([u_vec, h_hat])
            _, g_all = _eval_is_gh_val_grad(pv, mu_anc, lsd_anc, L_anc, need_grad=True)
            return np.zeros(eng.q_u) if g_all is None else g_all[: eng.q_u]

        H_u = eval_colored_hessian(grad_u_gh, u_hat, eng.hess_rows, eng.hess_cols, eng.color_groups)
        L_perm, perm, _ = rcm_cholesky(H_u)
        draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
    else:
        draws_u = np.zeros((S_draws, 0), dtype=np.float64)

    if eng.dim_h > 0:
        def grad_h_gh(h_vec: np.ndarray) -> np.ndarray:
            pv = np.concatenate([u_hat, h_vec])
            _, g_all = _eval_is_gh_val_grad(pv, mu_anc, lsd_anc, L_anc, need_grad=True)
            return np.zeros(eng.dim_h) if g_all is None else g_all[eng.q_u :]

        g0_h = grad_h_gh(h_hat)
        H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
        eps_fd = 1e-4
        for i in range(eng.dim_h):
            dh = np.zeros(eng.dim_h)
            dh[i] = eps_fd
            H_h[:, i] = (grad_h_gh(h_hat + dh) - g0_h) / eps_fd
        H_h = 0.5 * (H_h + H_h.T)
        Lh_perm, ph_perm, _ = rcm_cholesky(H_h)
        draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
    else:
        draws_h = np.zeros((S_draws, 0), dtype=np.float64)

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
    vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    # Exact importance-weighted GH unit EAP / PSD in natural latent space
    with torch.no_grad():
        u_det_t = torch.tensor(u_hat, dtype=torch.float64, device=eng.device)
        h_det_t = torch.tensor(h_hat, dtype=torch.float64, device=eng.device)
        p_e, _, _ = eng._unpack_env(u_det_t, h_det_t)
        um_chunks: List[np.ndarray] = []
        us_chunks: List[np.ndarray] = []
        step_c = chunk_n if use_chunks else eng.n_units
        for i0 in range(0, eng.n_units, step_c):
            i1 = min(eng.n_units, i0 + step_c)
            idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device) if use_chunks else None
            z_s = mu_anc[i0:i1].unsqueeze(1) + torch.einsum("nij,qj->nqi", L_anc[i0:i1], Z_gh_t)
            lj = eng._unit_log_joint_cont(z_s, p_e, unit_idx=idx)
            log_q = log_phi_gh_t.unsqueeze(0) - lsd_anc[i0:i1].sum(dim=1, keepdim=True)
            w_p = torch.softmax(lw_gh_t.unsqueeze(0) + lj - log_q, dim=1)
            l1_t = eng._build_l1_cont_tensors(z_s, p_e, unit_idx=idx)
            th_list = []
            for p_meta in eng.l1_cont:
                tk = l1_t[p_meta["var"]]
                if tk.ndim == 2:
                    tk = tk.unsqueeze(-1)
                th_list.append(tk)
            th_all = torch.cat(th_list, dim=-1)
            eap_c = torch.einsum("nq,nqk->nk", w_p, th_all)
            var_c = torch.einsum("nq,nqk->nk", w_p, (th_all - eap_c.unsqueeze(1)) ** 2).clamp(min=0.0)
            um_chunks.append(eap_c.cpu().numpy())
            us_chunks.append(torch.sqrt(var_c).cpu().numpy())
        unit_mean = np.vstack(um_chunks)
        unit_sd = np.vstack(us_chunks)

    max_grad = float(np.max(np.abs(res_opt.jac))) if getattr(res_opt, "jac", None) is not None else 0.0
    conv_ok = bool(np.isfinite(final_elbo) and (getattr(res_opt, "success", True) or max_grad < 1e-2))

    return _make_fit_result(
        par_names=eng.par_names,
        estimate=est,
        sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
        vcov=vc,
        draws=draws_nat,
        log_evidence=final_elbo,
        converged=conv_ok,
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics={
            "method": "iwvi",
            "rule": "gh",
            "objective": "iwvi_gh",
            "optimizer": "lbfgs",
            "points": int(n_gh_q),
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": eng.n_colors,
            "cov_type": "full" if full_cov else "diag",
            "outer_method": "iwvi",
            "pareto_k_h": None,
            "steps": int(stage2_nit),
            "stage1_nit": int(getattr(res_stage1, "nit", 0)),
            "n_reanchor": int(n_reanchor),
            "se_method": "marginal_gh_hess",
        },
    )


def solve_gva(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="gva", **kwargs)


def solve_iwvi(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    if bool(kwargs.get("amortized", False)):
        akw = dict(kwargs)
        if akw.get("points") is not None and akw.get("gh_points") is None:
            akw["gh_points"] = int(akw["points"])
        return solve_amvi(eng, **akw)
    rule = str(kwargs.get("rule", "mc") or "mc").lower()
    if rule not in ("mc", "gh"):
        raise ValueError(f"Unsupported VI integration rule '{rule}' (use 'mc' or 'gh').")
    K_val = max(1, int(kwargs.get("K", 16)))
    if rule == "gh":
        if K_val == 1:
            gkw = dict(kwargs)
            if gkw.get("points") is not None and gkw.get("gh_points") is None:
                gkw["gh_points"] = int(gkw["points"])
            return solve_gvaq(eng, **gkw)
        return _solve_iwvi_gh(eng, **kwargs)
    return _solve_vi_core(eng, method="iwvi", **kwargs)


def _adaptive_gvaq_maxiter(n_vars: int) -> int:
    """Adaptive L-BFGS-B iteration cap scaling smoothly with joint (psi, phi) dimension."""
    return int(max(400, min(2000, round(250.0 + 40.0 * math.sqrt(max(1, int(n_vars)) / 100.0)))))


def _eval_gvaq_fg(
    eng: GLLVAMPyTorchEngine,
    x_vec: np.ndarray,
    p_psi: int,
    r_phi: int,
    full_cov: bool,
    gh_x: torch.Tensor,
    gh_w: torch.Tensor,
    need_grad: bool = True,
) -> Tuple[float, Optional[np.ndarray]]:
    """
    Exact 1D-GH negative ELBO (and gradient) with automatic unit chunking whenever
    N * Q_gh * R_max > 1.5M so peak RAM stays flat at large N (e.g., N >= 10,000).
    """
    q_gh = int(gh_x.numel())
    psi_np = x_vec[:p_psi]
    phi_np = x_vec[p_psi:].reshape(eng.n_units, r_phi)
    elem_budget = 1_500_000
    if eng.n_units * q_gh * eng._max_r_ov <= elem_budget or eng.n_units <= 256:
        psi_v = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
        phi_v = torch.tensor(phi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
        u_t = psi_v[: eng.q_u]
        h_t = psi_v[eng.q_u :]
        p_e, lp_u_e, lp_h_e = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_v, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w)
        loss = -(torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u_e + lp_h_e)
        if not need_grad:
            return float(loss.item()), None
        gp, gph = torch.autograd.grad(loss, (psi_v, phi_v))
        return float(loss.item()), np.concatenate([gp.detach().cpu().numpy(), gph.detach().cpu().numpy().reshape(-1)])

    chunk_n = max(256, int(elem_budget // max(1, q_gh * eng._max_r_ov)))
    g_psi_acc = np.zeros(p_psi, dtype=np.float64)
    g_phi_acc = np.zeros((eng.n_units, r_phi), dtype=np.float64)

    psi_p = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
    _, lp_u0, lp_h0 = eng._unpack_env(psi_p[: eng.q_u], psi_p[eng.q_u :])
    neg_pr = -(lp_u0 + lp_h0)
    total_loss = float(neg_pr.item())
    if need_grad and p_psi > 0:
        gp0 = torch.autograd.grad(neg_pr, psi_p, allow_unused=True)[0]
        if gp0 is not None:
            g_psi_acc += gp0.detach().cpu().numpy()

    for i0 in range(0, eng.n_units, chunk_n):
        i1 = min(eng.n_units, i0 + chunk_n)
        idx = torch.arange(i0, i1, dtype=torch.long, device=eng.device)
        psi_c = torch.tensor(psi_np, dtype=torch.float64, device=eng.device, requires_grad=need_grad)
        phi_c = torch.tensor(phi_np[i0:i1], dtype=torch.float64, device=eng.device, requires_grad=need_grad)
        p_e, _, _ = eng._unpack_env(psi_c[: eng.q_u], psi_c[eng.q_u :])
        mu_e, lsd_e, L_e = _unpack_phi(phi_c, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w, unit_idx=idx)
        loss_c = -torch.where(eng.has_obs_unit[idx], u_elbo, torch.zeros_like(u_elbo)).sum()
        total_loss += float(loss_c.item())
        if need_grad:
            gp_c, gph_c = torch.autograd.grad(loss_c, (psi_c, phi_c), allow_unused=True)
            if gp_c is not None:
                g_psi_acc += gp_c.detach().cpu().numpy()
            if gph_c is not None:
                g_phi_acc[i0:i1] = gph_c.detach().cpu().numpy()

    if not need_grad:
        return total_loss, None
    return total_loss, np.concatenate([g_psi_acc, g_phi_acc.reshape(-1)])


def solve_gvaq(
    eng: GLLVAMPyTorchEngine,
    gh_points: int = 15,
    maxiter: Optional[int] = None,
    S_draws: int = 1000,
    seed: int = 1,
    cov: str = "auto",
    se: str = "schur",
    **_: Any,
) -> FitResult:
    """
    Deterministic 1D Gauss-Hermite Gaussian Variational Approximation (GVAQ)
    with full-Cholesky q(z_i), joint L-BFGS-B optimization, and exact Schur-complement
    (LRVB) covariance over ALL certified GLLVAM graphs (any d_theta >= 1).
    """
    if eng.d_theta <= 0:
        raise ValueError("gvaq() requires continuous Layer 1 latents (d_theta > 0); use cvb().")
    if eng.C_classes > 1:
        raise ValueError(f"gvaq() does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use cvb().")

    # Guard against nonlinear eta(theta) (e.g. unfolding models, neural IRT): 1D-GH collapse requires affinity
    if not _is_eta_affine_in_theta(eng):
        if eng.d_theta <= 3:
            res_fb = _solve_iwvi_gh(
                eng, points=int(gh_points), maxiter=maxiter, S_draws=S_draws, seed=seed, cov=cov
            )
            res_fb.diagnostics["affine_fallback"] = True
            res_fb.diagnostics["requested_method"] = "gvaq"
            res_fb.diagnostics["fallback_reason"] = "non_affine_eta_in_theta"
            return res_fb
        res_fb = _solve_vi_core(
            eng, method="gva", K=16, steps=600, S_draws=S_draws, seed=seed, cov=cov, se=se
        )
        res_fb.diagnostics["affine_fallback"] = True
        res_fb.diagnostics["requested_method"] = "gvaq"
        res_fb.diagnostics["fallback_reason"] = "non_affine_eta_in_theta"
        return res_fb

    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
    r_phi = _phi_dim(eng.d_theta, full_cov)
    p_psi = eng.q_u + eng.dim_h
    n_vars = p_psi + eng.n_units * r_phi
    eff_maxiter = _adaptive_gvaq_maxiter(n_vars) if (maxiter is None or int(maxiter) <= 0) else int(maxiter)

    x_1d, lw_1d = gh_grid_nd(1, max(5, int(gh_points)))
    gh_x = torch.as_tensor(x_1d[:, 0], dtype=torch.float64, device=eng.device)
    gh_w = torch.as_tensor(np.exp(lw_1d), dtype=torch.float64, device=eng.device)

    def neg_gvaq_elbo(psi_t: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, lp_u_e, lp_h_e = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_t, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w)
        tot = torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u_e + lp_h_e
        return -tot

    def neg_gvaq_unit_chunk(psi_t: torch.Tensor, phi_c: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, _, _ = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_c, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w, unit_idx=idx)
        return -torch.where(eng.has_obs_unit[idx], u_elbo, torch.zeros_like(u_elbo)).sum()

    u_init, h_init = eng._smart_init()
    phi_init = np.zeros((eng.n_units, r_phi), dtype=np.float64)
    phi_init[:, eng.d_theta : 2 * eng.d_theta] = -0.35
    x0 = np.concatenate([u_init, h_init, phi_init.reshape(-1)])

    def fg_lbfgs(x_vec: np.ndarray):
        val, g_all = _eval_gvaq_fg(eng, x_vec, p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=True)
        return val, g_all

    res = optimize.minimize(
        fg_lbfgs, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": eff_maxiter, "ftol": 1e-11, "gtol": 1e-5, "maxcor": 20},
    )
    psi_hat = res.x[:p_psi].copy()
    phi_hat = res.x[p_psi:].reshape(eng.n_units, r_phi).copy()
    u_hat = psi_hat[: eng.q_u]
    h_hat = psi_hat[eng.q_u :]
    final_elbo = -float(res.fun)
    max_grad = float(np.max(np.abs(res.jac))) if res.jac is not None else float("nan")

    with torch.no_grad():
        phi_det = torch.tensor(phi_hat, dtype=torch.float64, device=eng.device)
        mu_det, _, L_det = _unpack_phi(phi_det, eng.d_theta, full_cov)

    se_eff = "schur" if str(se).lower() in ("auto", "schur") else str(se).lower()
    if p_psi == 0:
        draws_u = np.zeros((S_draws, 0), dtype=np.float64)
        draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        se_meta = {"se_method": "none"}
    elif se_eff == "schur":
        with compiled_kernels(False):
            draws_u, draws_h, se_meta = _compute_schur_vcov(
                eng, neg_gvaq_elbo, psi_hat, phi_hat, S_draws, rng,
                unit_obj_fn=neg_gvaq_unit_chunk, gh_x=gh_x, gh_w=gh_w, full_cov=full_cov,
            )
    else:
        # Chunked colored conditional Hessian (memory-safe at large N and O(n_colors) fast)
        phi_flat = phi_hat.reshape(-1)
        c_rows, c_cols, c_groups = _vi_cond_coloring(eng)

        def grad_psi_chunked(pv: np.ndarray) -> np.ndarray:
            _, g_all = _eval_gvaq_fg(eng, np.concatenate([pv, phi_flat]), p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=True)
            return g_all[:p_psi]

        if eng.q_u > 0:
            H_u = eval_colored_hessian(
                lambda uv: grad_psi_chunked(np.concatenate([uv, h_hat]))[: eng.q_u],
                u_hat, c_rows, c_cols, c_groups,
            )
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)
        if eng.dim_h > 0:
            g0_h = grad_psi_chunked(psi_hat)[eng.q_u :]
            H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
            eps_fd = 1e-4
            for m in range(eng.dim_h):
                dh = np.zeros(eng.dim_h)
                dh[m] = eps_fd
                H_h[:, m] = (grad_psi_chunked(np.concatenate([u_hat, h_hat + dh]))[eng.q_u :] - g0_h) / eps_fd
            Lh_perm, ph_perm, _ = rcm_cholesky(0.5 * (H_h + H_h.T))
            draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
        else:
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        se_meta = {"se_method": "naive_hess", "n_colors_cond": len(c_groups)}

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
    vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    unit_mean, unit_sd = _vi_unit_scores(
        eng, mu_det, L_det,
        torch.tensor(u_hat, dtype=torch.float64, device=eng.device),
        torch.tensor(h_hat, dtype=torch.float64, device=eng.device),
    )

    conv_ok = bool(np.isfinite(final_elbo) and (res.success or max_grad < 1e-2))
    hit_maxiter = bool((not conv_ok) and int(res.nit) >= eff_maxiter)

    return _make_fit_result(
        par_names=eng.par_names,
        estimate=est,
        sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
        vcov=vc,
        draws=draws_nat,
        log_evidence=final_elbo,
        converged=conv_ok,
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics={
            "method": "gvaq",
            "rule": "gh",
            "objective": "gvaq",
            "optimizer": "lbfgs",
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "gh_points": int(gh_points),
            "nit": int(res.nit),
            "maxiter_used": int(eff_maxiter),
            "hit_maxiter": hit_maxiter,
            "max_grad": max_grad,
            "cov_type": "full" if full_cov else "diag",
            "outer_method": "gvaq",
            "pareto_k_h": None,
            **se_meta,
        },
    )


def _build_encoder_features(eng: GLLVAMPyTorchEngine) -> torch.Tensor:
    """Build standardized per-unit input feature matrix [N, D_in] from observed outcomes for amvi()."""
    feats: List[torch.Tensor] = []
    for ov in eng.outcomes:
        pk = eng.outcome_packs[ov["name"]]
        y_t = pk["env"][ov["name"]].squeeze(1).to(torch.float64)  # [N, R_ov]
        m_t = pk["mask"].squeeze(1).to(torch.float64)
        if y_t.ndim == 1:
            y_t = y_t.unsqueeze(1)
            m_t = m_t.unsqueeze(1)
        y_clean = torch.where(m_t > 0.5, y_t, torch.zeros_like(y_t))
        denom = m_t.sum(dim=0, keepdim=True).clamp(min=1.0)
        mean_j = (y_clean * m_t).sum(dim=0, keepdim=True) / denom
        var_j = (((y_clean - mean_j) ** 2) * m_t).sum(dim=0, keepdim=True) / denom
        sd_j = torch.sqrt(var_j.clamp(min=1e-4))
        z_y = torch.where(m_t > 0.5, (y_clean - mean_j) / sd_j, torch.zeros_like(y_clean))
        feats.append(z_y)
        if bool((m_t < 0.5).any().item()):
            feats.append(m_t)
    return torch.cat(feats, dim=1)


def solve_amvi(
    eng: GLLVAMPyTorchEngine,
    gh_points: int = 15,
    hidden: int = 64,
    steps: int = 400,
    batch: int = 256,
    lr: float = 0.02,
    polish: int = 30,
    S_draws: int = 1000,
    seed: int = 1,
    cov: str = "auto",
    se: str = "schur",
    pretrain_dtype: str = "auto",
    **_: Any,
) -> FitResult:
    """
    Amortized Variational Inference (AMVI) with a PyTorch MLP recognition network
    f_omega(y_i) -> (mu_i, vech(L_i)) trained directly on the deterministic 1D Gauss-Hermite
    ELBO (zero MC gradient variance even with minibatching), plus optional L-BFGS polish
    and exact Schur-complement (LRVB) covariance.
    """
    if eng.d_theta <= 0:
        raise ValueError("amvi() requires continuous Layer 1 latents (d_theta > 0); use cvb().")
    if eng.C_classes > 1:
        raise ValueError(f"amvi() does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use cvb().")

    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))
    pt_dtype = _resolve_pretrain_dtype(pretrain_dtype, eng.device)

    full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
    r_phi = _phi_dim(eng.d_theta, full_cov)
    p_psi = eng.q_u + eng.dim_h

    eta_is_affine = _is_eta_affine_in_theta(eng)
    if not eta_is_affine:
        # Non-affine eta(theta) (e.g. unfolding / neural IRT): fall back to exact product-GH (d<=3) or MC-ELBO
        if eng.d_theta <= 3:
            res_fb = _solve_iwvi_gh(
                eng, points=int(gh_points), steps=max(100, int(steps)), S_draws=S_draws, seed=seed, cov=cov
            )
            res_fb.diagnostics["affine_fallback"] = True
            res_fb.diagnostics["requested_method"] = "amvi"
            res_fb.diagnostics["fallback_reason"] = "non_affine_eta_in_theta"
            return res_fb
        res_fb = _solve_vi_core(
            eng, method="iwvi", K=16, batch=batch, steps=steps, lr=lr, S_draws=S_draws, seed=seed, cov=cov, se=se
        )
        res_fb.diagnostics["affine_fallback"] = True
        res_fb.diagnostics["requested_method"] = "amvi"
        res_fb.diagnostics["fallback_reason"] = "non_affine_eta_in_theta"
        return res_fb

    x_1d, lw_1d = gh_grid_nd(1, max(5, int(gh_points)))
    gh_x = torch.as_tensor(x_1d[:, 0], dtype=torch.float64, device=eng.device)
    gh_w = torch.as_tensor(np.exp(lw_1d), dtype=torch.float64, device=eng.device)

    X_feat = _build_encoder_features(eng)
    X_feat_pt = X_feat if pt_dtype == torch.float64 else X_feat.to(dtype=pt_dtype)
    D_in = int(X_feat.shape[1])
    h_dim = max(16, int(hidden))
    encoder = nn.Sequential(
        nn.Linear(D_in, h_dim, dtype=pt_dtype),
        nn.LayerNorm(h_dim, dtype=pt_dtype),
        nn.SiLU(),
        nn.Linear(h_dim, h_dim, dtype=pt_dtype),
        nn.LayerNorm(h_dim, dtype=pt_dtype),
        nn.SiLU(),
        nn.Linear(h_dim, r_phi, dtype=pt_dtype),
    ).to(eng.device)
    # Initialize final layer near (mu=0, log_sd=-0.35, tril=0)
    with torch.no_grad():
        encoder[-1].weight.mul_(0.05)
        encoder[-1].bias.zero_()
        encoder[-1].bias[eng.d_theta : 2 * eng.d_theta] = -0.35

    n_enc_params = sum(int(p.numel()) for p in encoder.parameters())
    use_compile_enc = bool(_.get("_use_compile", False))
    encoder_fwd, _ = maybe_compile(encoder, enabled=use_compile_enc, dynamic=True)

    u_init, h_init = eng._smart_init()
    u_param = torch.tensor(u_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.q_u > 0))
    h_param = torch.tensor(h_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.dim_h > 0))

    opt_params = list(encoder.parameters()) + ([u_param] if eng.q_u > 0 else []) + ([h_param] if eng.dim_h > 0 else [])
    opt = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)

    obs_units = torch.nonzero(eng.has_obs_unit, as_tuple=False).squeeze(-1)
    n_active = int(obs_units.numel())
    use_mb = (int(batch) > 0) and (int(batch) < n_active)

    for _ in range(int(steps)):
        opt.zero_grad()
        p_e, lp_u, lp_h = eng._unpack_env(u_param, h_param)
        if use_mb:
            perm_b = torch.randperm(n_active, generator=gen, device=eng.device)[: int(batch)]
            b_idx = obs_units[perm_b]
            scale_n = float(n_active) / float(len(b_idx))
            phi_b = encoder_fwd(X_feat_pt[b_idx])
        else:
            b_idx = obs_units if n_active < eng.n_units else None
            scale_n = 1.0
            phi_b = encoder_fwd(X_feat_pt[b_idx] if b_idx is not None else X_feat_pt)
        if phi_b.dtype != torch.float64:
            phi_b = phi_b.to(torch.float64)
        mu_b, lsd_b, L_b = _unpack_phi(phi_b, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_b, lsd_b, L_b, p_e, gh_x, gh_w, unit_idx=b_idx)
        elbo = u_elbo.sum() * scale_n + lp_u + lp_h
        (-elbo).backward()
        torch.nn.utils.clip_grad_norm_(opt_params, max_norm=20.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        phi_enc = encoder(X_feat_pt).detach().to(torch.float64)
    psi_hat = np.concatenate([u_param.detach().cpu().numpy(), h_param.detach().cpu().numpy()])
    phi_hat = phi_enc.cpu().numpy()

    def neg_gvaq_elbo(psi_t: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, lp_u_e, lp_h_e = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_t, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w)
        tot = torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u_e + lp_h_e
        return -tot

    def neg_gvaq_unit_chunk(psi_t: torch.Tensor, phi_c: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        u_t = psi_t[: eng.q_u]
        h_t = psi_t[eng.q_u :]
        p_e, _, _ = eng._unpack_env(u_t, h_t)
        mu_e, lsd_e, L_e = _unpack_phi(phi_c, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w, unit_idx=idx)
        return -torch.where(eng.has_obs_unit[idx], u_elbo, torch.zeros_like(u_elbo)).sum()

    # Evaluate pre-polish amortized ELBO (chunked cleanly for large N)
    x_start = np.concatenate([psi_hat, phi_hat.reshape(-1)])
    with torch.no_grad():
        loss_am, _ = _eval_gvaq_fg(eng, x_start, p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=False)
        elbo_amortized = -float(loss_am)

    # Optional semi-amortized L-BFGS polish closes the amortization gap & ensures grad_phi = 0 for Schur SE
    if int(polish) > 0:
        def fg_pol(x_vec: np.ndarray):
            val, g_all = _eval_gvaq_fg(eng, x_vec, p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=True)
            return val, g_all

        r_pol = optimize.minimize(
            fg_pol, x_start, method="L-BFGS-B", jac=True,
            options={"maxiter": int(polish), "ftol": 1e-11, "gtol": 1e-5},
        )
        if np.all(np.isfinite(r_pol.x)):
            psi_hat = r_pol.x[:p_psi].copy()
            phi_hat = r_pol.x[p_psi:].reshape(eng.n_units, r_phi).copy()

    u_hat = psi_hat[: eng.q_u]
    h_hat = psi_hat[eng.q_u :]
    with torch.no_grad():
        phi_det = torch.tensor(phi_hat, dtype=torch.float64, device=eng.device)
        loss_fin, _ = _eval_gvaq_fg(
            eng, np.concatenate([psi_hat, phi_hat.reshape(-1)]), p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=False
        )
        final_elbo = -float(loss_fin)
        mu_det, _, L_det = _unpack_phi(phi_det, eng.d_theta, full_cov)

    se_eff = "schur" if str(se).lower() in ("auto", "schur") else str(se).lower()
    if p_psi == 0:
        draws_u = np.zeros((S_draws, 0), dtype=np.float64)
        draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        se_meta = {"se_method": "none"}
    elif se_eff == "schur":
        with compiled_kernels(False):
            draws_u, draws_h, se_meta = _compute_schur_vcov(
                eng, neg_gvaq_elbo, psi_hat, phi_hat, S_draws, rng,
                unit_obj_fn=neg_gvaq_unit_chunk, gh_x=gh_x, gh_w=gh_w, full_cov=full_cov,
            )
    else:
        phi_flat = phi_hat.reshape(-1)
        c_rows, c_cols, c_groups = _vi_cond_coloring(eng)

        def grad_psi_am(pv: np.ndarray) -> np.ndarray:
            _, g_all = _eval_gvaq_fg(eng, np.concatenate([pv, phi_flat]), p_psi, r_phi, full_cov, gh_x, gh_w, need_grad=True)
            return g_all[:p_psi]

        if eng.q_u > 0:
            H_u = eval_colored_hessian(
                lambda uv: grad_psi_am(np.concatenate([uv, h_hat]))[: eng.q_u],
                u_hat, c_rows, c_cols, c_groups,
            )
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)
        if eng.dim_h > 0:
            g0_h = grad_psi_am(psi_hat)[eng.q_u :]
            H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
            eps_fd = 1e-4
            for m in range(eng.dim_h):
                dh = np.zeros(eng.dim_h)
                dh[m] = eps_fd
                H_h[:, m] = (grad_psi_am(np.concatenate([u_hat, h_hat + dh]))[eng.q_u :] - g0_h) / eps_fd
            Lh_perm, ph_perm, _ = rcm_cholesky(0.5 * (H_h + H_h.T))
            draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
        else:
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        se_meta = {"se_method": "naive_hess", "n_colors_cond": len(c_groups)}

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
    vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    unit_mean, unit_sd = _vi_unit_scores(
        eng, mu_det, L_det,
        torch.tensor(u_hat, dtype=torch.float64, device=eng.device),
        torch.tensor(h_hat, dtype=torch.float64, device=eng.device),
    )

    return _make_fit_result(
        par_names=eng.par_names,
        estimate=est,
        sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
        vcov=vc,
        draws=draws_nat,
        log_evidence=final_elbo,
        converged=bool(np.isfinite(final_elbo)),
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics={
            "method": "amvi",
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "gh_points": int(gh_points),
            "hidden": int(h_dim),
            "encoder_params": int(n_enc_params),
            "free_vi_params": int(eng.n_units * r_phi),
            "elbo_amortized": elbo_amortized,
            "amortization_gap": float(final_elbo - elbo_amortized),
            "cov_type": "full" if full_cov else "diag",
            "outer_method": "amvi",
            "pareto_k_h": None,
            "pretrain_dtype": "float32" if pt_dtype == torch.float32 else "float64",
            **se_meta,
        },
    )
