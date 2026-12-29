"""
EGM-Hardened Generic 3-Layer GLLVAM PyTorch + SciPy Engine (`pyjaba` v0.1.0).

Supports:
  - SOLVER_REGISTRY / @register_solver for plugging in new inference algorithms
  - Strict Schema v1.0 validation (`validate_spec`)
  - Single unified PyTorch bijector source (used for BOTH autograd & post-sampling draws!)
  - Continuous Layer 1 (`normal` + recursive SEM + `multi_normal` with `cov` or `sd` + `corr`)
  - Discrete & Hybrid continuous+discrete Layer 1 (categorical prob/logit, multi-column binary DCM)
  - Multi-outcome models with differing observation lengths
  - Built-in solvers: `cvb` (3-layer AGHQ/discrete + Distance-2 colored RCM Cholesky + AGHQ/Vehtari PSIS),
    `gva`, and `iwvi` (auto-decoding / high-dim d_theta > 3 & dim_h <= 15).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg, optimize

from .ast_eval import eval_ast
from .ops import (
    _LOG_2PI,
    biject_block,
    flatten_fortran_np,
    gh_grid_nd,
    log_prior_block,
    outcome_loglik_safe,
    psis_smooth_log_weights,
    resolve_device,
)
from .sparse_hess import (
    eval_colored_hessian,
    greedy_distance2_coloring,
    rcm_cholesky,
    sample_from_rcm_cholesky,
)

torch.set_default_dtype(torch.float64)

SUPPORTED_SCHEMA_MAJOR = 1
SOLVER_REGISTRY: Dict[str, Callable[..., "FitResult"]] = {}


def register_solver(*names: str):
    """Register a custom solver: fn(engine, **kwargs) -> FitResult."""
    def _dec(fn: Callable[..., "FitResult"]):
        for nm in names:
            SOLVER_REGISTRY[nm] = fn
        return fn
    return _dec


def validate_spec(spec: Dict[str, Any]) -> None:
    """Validate Schema v1.0 compatibility and GLLVAM certification before compilation."""
    if not isinstance(spec, dict):
        raise ValueError("pyjaba: `spec` must be a dict conforming to GLLVAM Schema v1.0.")
    ver = str(spec.get("schema_version", "1.0"))
    try:
        major = int(ver.split(".")[0])
    except Exception as exc:
        raise ValueError(f"pyjaba: malformed schema_version '{ver}'.") from exc
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise ValueError(
            f"pyjaba: incompatible spec schema_version '{ver}' (expected major version {SUPPORTED_SCHEMA_MAJOR}.x)."
        )
    if "certified" in spec and not bool(spec["certified"]):
        raise ValueError(
            "pyjaba: spec is marked certified=False (non-GLLVAM graph); use a general MCMC fallback such as jaba::gibbs()."
        )
    for req_key in ("counts", "outcomes", "layer1_cont", "layer1_disc", "layer2_u", "layer3_h"):
        if req_key not in spec:
            raise ValueError(f"pyjaba: spec missing required key '{req_key}'.")


def load_data_bin(bin_path: str, manifest: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Read lossless little-endian Fortran-order float64/int32 arrays packed by jaba.ir::graph_gllvam_spec()."""
    out: Dict[str, np.ndarray] = {}
    if not isinstance(manifest, dict) or len(manifest) == 0:
        return out
    with open(bin_path, "rb") as f:
        raw = f.read()
    for name, info in manifest.items():
        dt = np.dtype("<i4") if info["dtype"] == "int32" else np.dtype("<f8")
        off = int(info["offset"])
        nb = int(info["nbytes"])
        raw_shp = info["shape"]
        shp = tuple(int(s) for s in (raw_shp if isinstance(raw_shp, list) else [raw_shp]))
        count = nb // dt.itemsize
        arr = np.frombuffer(raw, dtype=dt, offset=off, count=count)
        order = str(info.get("order", "F"))
        if len(shp) > 1:
            arr = arr.reshape(shp, order=order).copy(order="C")
        else:
            arr = arr.reshape(shp).copy()
        out[name] = arr
    return out


@dataclass
class FitResult:
    par_names: List[str]
    estimate: np.ndarray
    sd: np.ndarray
    vcov: np.ndarray
    draws: np.ndarray
    log_evidence: float
    converged: bool
    unit_mean: Optional[np.ndarray]
    unit_sd: Optional[np.ndarray]
    diagnostics: Dict[str, Any]
    unit_probs: Optional[np.ndarray] = None

    def summary(self, max_rows: int = 25) -> str:
        """Return a clean English tabular summary of parameter estimates and diagnostics."""
        meth = self.diagnostics.get("method", "cvb")
        sec = self.diagnostics.get("fit_sec", float("nan"))
        lines = [
            f"pyjaba {meth}() fit (converged={self.converged}, log_evidence={self.log_evidence:.4f}, fit_sec={sec:.3f}s)"
        ]
        if self.diagnostics.get("pareto_k_h") is not None:
            lines.append(f"  Outer PSIS Pareto k_hat = {self.diagnostics['pareto_k_h']:.3f}")
        lines.append(f"  {'parameter':<16s} {'mean':>10s} {'sd':>10s} {'q2.5%':>10s} {'q97.5%':>10s}")
        n_show = min(len(self.par_names), int(max_rows))
        for i in range(n_show):
            if self.draws.shape[0] >= 10:
                q025, q975 = np.quantile(self.draws[:, i], [0.025, 0.975])
            else:
                q025 = self.estimate[i] - 1.96 * self.sd[i]
                q975 = self.estimate[i] + 1.96 * self.sd[i]
            lines.append(
                f"  {self.par_names[i]:<16s} {self.estimate[i]:10.4f} {self.sd[i]:10.4f} {q025:10.4f} {q975:10.4f}"
            )
        if len(self.par_names) > n_show:
            lines.append(f"  ... ({len(self.par_names) - n_show} more parameters)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary(max_rows=15)

    def coef(self) -> Dict[str, float]:
        return {nm: float(val) for nm, val in zip(self.par_names, self.estimate)}


class GLLVAMPyTorchEngine:
    """Generic 3-layer GLLVAM engine built strictly from GLLVAM Schema v1.0 spec."""

    def __init__(
        self,
        spec: Dict[str, Any],
        raw_data: Dict[str, np.ndarray],
        n_gh: int = 11,
        threads: int = 1,
        device: str = "cpu",
    ):
        if threads is not None and int(threads) > 0:
            torch.set_num_threads(int(threads))
        t0 = time.perf_counter()
        validate_spec(spec)
        self.device = resolve_device(device)
        self.spec = spec
        self.n_gh = int(n_gh)
        self.counts = spec["counts"]
        self.d_theta = int(self.counts["d_theta"])
        self.C_classes = int(self.counts["C_classes"])
        self.dim_h = int(self.counts["dim_h"])
        self.q_u = int(self.counts["q_u"])
        self.n_units = int(self.counts["n_units"])
        self.n_obs = int(self.counts["n_obs"])
        self.primary_plate = spec.get("primary_plate")

        self.outcomes = spec["outcomes"]
        self.l1_cont = spec["layer1_cont"]
        self.l1_disc = spec["layer1_disc"]
        self.l2_blocks = spec["layer2_u"]
        self.l3_blocks = spec["layer3_h"]

        if len(self.l1_disc) > 1:
            raise NotImplementedError(
                "Joint multi-variable discrete Layer 1 models are not yet supported in pyjaba v0.1.0; "
                "encode attributes into one categorical latent c or use jaba::gibbs()."
            )

        self.h_slices: List[Tuple[Dict[str, Any], int, int, Tuple[int, ...]]] = []
        off = 0
        for blk in self.l3_blocks:
            d = int(blk["unc_dim"])
            shp = tuple(int(s) for s in (blk["shape"] if isinstance(blk.get("shape"), list) else [blk["dim"]]))
            self.h_slices.append((blk, off, off + d, shp))
            off += d

        self.u_slices: List[Tuple[Dict[str, Any], int, int, Tuple[int, ...]]] = []
        off = 0
        for blk in self.l2_blocks:
            d = int(blk["unc_dim"])
            shp = tuple(int(s) for s in (blk["shape"] if isinstance(blk.get("shape"), list) else [blk["dim"]]))
            self.u_slices.append((blk, off, off + d, shp))
            off += d

        # Natural parameter names in Fortran column-major order (matching jaba.ir)
        self.par_names: List[str] = []
        for blk in self.l3_blocks + self.l2_blocks:
            v = blk["var"]
            shp = tuple(int(s) for s in (blk["shape"] if isinstance(blk.get("shape"), list) else [blk["dim"]]))
            d_nat = int(blk["dim"])
            if d_nat == 1 and len(shp) == 1:
                self.par_names.append(v)
            elif len(shp) == 1:
                self.par_names.extend([f"{v}[{i}]" for i in range(1, d_nat + 1)])
            else:
                for flat_idx in range(d_nat):
                    coords = np.unravel_index(flat_idx, shp, order="F")
                    coord_str = ",".join(str(c + 1) for c in coords)
                    self.par_names.append(f"{v}[{coord_str}]")

        manifest = spec.get("data_manifest", {}) or {}
        index_cols = set(spec.get("index_cols", []) or [])

        self.raw_tensors: Dict[str, torch.Tensor] = {}
        for k, arr in raw_data.items():
            arr_np = np.asarray(arr)
            dt = torch.long if np.issubdtype(arr_np.dtype, np.integer) else torch.float64
            t = torch.as_tensor(arr_np, dtype=dt, device=self.device)
            is_sc = bool(manifest.get(k, {}).get("is_scalar", arr_np.ndim == 0))
            if is_sc and t.ndim == 1 and t.numel() == 1:
                t = t.reshape(())
            self.raw_tensors[k] = t

        # Pack each outcome independently into [N, 1, R_ov] (supports differing lengths across outcomes)
        self.outcome_packs: Dict[str, Dict[str, Any]] = {}
        has_any_obs = np.zeros(max(1, self.n_units), dtype=bool)
        is_direct_1d = (self.d_theta == 0 and self.C_classes == 1)

        for ov in self.outcomes:
            ov_name = ov["name"]
            n_ov = int(ov["n_obs"])
            ov_plate = ov.get("plate")
            ov_obs_cols = set(ov.get("obs_cols", []) or [])
            ov_env = dict(self.raw_tensors)

            if is_direct_1d:
                y_t = ov_env[ov_name]
                vmask = torch.isfinite(y_t.to(torch.float64))
                self.outcome_packs[ov_name] = {
                    "env": ov_env, "mask": vmask, "r_max": 1, "plate": None, "context": "unit",
                }
                has_any_obs[:] = True
            elif isinstance(ov_plate, str) and ov_plate in raw_data:
                p_col = np.asarray(raw_data[ov_plate], dtype=np.int64) - 1
                if p_col.size > 0 and (int(p_col.min()) < 0 or int(p_col.max()) >= self.n_units):
                    raise IndexError(
                        f"plate '{ov_plate}' has out-of-range indices [{int(p_col.min()) + 1}, {int(p_col.max()) + 1}] "
                        f"for n_units = {self.n_units}"
                    )
                counts_u = np.bincount(p_col, minlength=self.n_units)
                has_any_obs |= (counts_u > 0)
                r_max = max(1, int(np.max(counts_u))) if self.n_units > 0 else 1
                order = np.argsort(p_col, kind="mergesort")
                pos_in_unit = np.empty(n_ov, dtype=np.int64)
                starts = np.zeros(self.n_units + 1, dtype=np.int64)
                np.cumsum(counts_u, out=starts[1:])
                for u_i in range(self.n_units):
                    c_i = counts_u[u_i]
                    if c_i > 0:
                        pos_in_unit[starts[u_i] : starts[u_i + 1]] = np.arange(c_i)
                u_sorted = p_col[order]
                mask_np = np.zeros((self.n_units, r_max), dtype=np.float64)
                mask_np[u_sorted, pos_in_unit] = 1.0
                u_mask = torch.as_tensor(mask_np, dtype=torch.float64, device=self.device).unsqueeze(1)

                for k, arr in raw_data.items():
                    arr_np = np.asarray(arr)
                    if k in ov_obs_cols and arr_np.ndim == 1 and len(arr_np) == n_ov:
                        if k in index_cols or np.issubdtype(arr_np.dtype, np.integer):
                            pad = np.ones((self.n_units, r_max), dtype=np.int64)
                            pad[u_sorted, pos_in_unit] = arr_np[order]
                            ov_env[k] = torch.as_tensor(pad, dtype=torch.long, device=self.device).unsqueeze(1)
                        else:
                            pad = np.zeros((self.n_units, r_max), dtype=np.float64)
                            pad[u_sorted, pos_in_unit] = arr_np[order]
                            ov_env[k] = torch.as_tensor(pad, dtype=torch.float64, device=self.device).unsqueeze(1)
                    elif arr_np.ndim == 2 and arr_np.shape[0] == n_ov and n_ov != self.n_units:
                        pad2 = np.zeros((self.n_units, r_max, arr_np.shape[1]), dtype=np.float64)
                        pad2[u_sorted, pos_in_unit, :] = arr_np[order, :]
                        ov_env[k] = torch.as_tensor(pad2, dtype=torch.float64, device=self.device).unsqueeze(1)

                y_t = ov_env[ov_name]
                vmask = (u_mask > 0.5) & torch.isfinite(y_t.to(torch.float64))
                self.outcome_packs[ov_name] = {
                    "env": ov_env, "mask": vmask, "r_max": r_max, "plate": ov_plate, "context": "obs",
                }
            else:
                has_any_obs[:] = True
                for k, arr in raw_data.items():
                    arr_np = np.asarray(arr)
                    if k in ov_obs_cols and arr_np.ndim == 1 and len(arr_np) == n_ov:
                        dt = torch.long if (k in index_cols or np.issubdtype(arr_np.dtype, np.integer)) else torch.float64
                        ov_env[k] = torch.as_tensor(arr_np, dtype=dt, device=self.device).view(self.n_units, 1, 1)
                y_t = ov_env[ov_name]
                vmask = torch.isfinite(y_t.to(torch.float64))
                self.outcome_packs[ov_name] = {
                    "env": ov_env, "mask": vmask, "r_max": 1, "plate": None, "context": "obs",
                }

        self.has_obs_unit = torch.as_tensor(has_any_obs[: self.n_units], dtype=torch.bool, device=self.device)

        if 1 <= self.d_theta <= 3:
            Z_np, lw_np = gh_grid_nd(self.d_theta, self.n_gh)
            log_phi_np = -0.5 * np.sum(Z_np**2, axis=1) - 0.5 * self.d_theta * _LOG_2PI
            self.Z_t = torch.as_tensor(Z_np, dtype=torch.float64, device=self.device)
            self.lw_adj_t = torch.as_tensor(lw_np - log_phi_np, dtype=torch.float64, device=self.device)
        else:
            self.Z_t = None
            self.lw_adj_t = None

        hp = spec.get("hessian_pattern", {}) or {}
        self.hess_rows = np.atleast_1d(np.asarray(hp.get("rows", []), dtype=np.int64))
        self.hess_cols = np.atleast_1d(np.asarray(hp.get("cols", []), dtype=np.int64))
        self.color_groups = greedy_distance2_coloring(self.q_u, self.hess_rows, self.hess_cols)
        self.n_colors = len(self.color_groups)
        self.compile_sec = time.perf_counter() - t0

    def _unpack_env(
        self, u_t: torch.Tensor, h_t: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        param_env = dict(self.raw_tensors)
        lp_h = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        lp_u = torch.tensor(0.0, dtype=torch.float64, device=self.device)

        l3_items = []
        for blk, a, b, shp in self.h_slices:
            p_args = [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
            nat, lj, aux_chol, free_nat = biject_block(h_t[a:b], blk, shp, p_args)
            param_env[blk["var"]] = nat
            l3_items.append((blk, nat, lj, aux_chol, free_nat, p_args))
        for blk, nat, lj, aux_chol, free_nat, p_args in l3_items:
            lp_h = lp_h + log_prior_block(nat, lj, blk["dist"], p_args, aux_chol=aux_chol, free_nat=free_nat)

        l2_items = []
        for blk, a, b, shp in self.u_slices:
            p_args_init = (
                [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
                if blk["bijector"] == "interval" else []
            )
            nat, lj, aux_chol, free_nat = biject_block(u_t[a:b], blk, shp, p_args_init)
            param_env[blk["var"]] = nat
            l2_items.append((blk, nat, lj, aux_chol, free_nat))
        for blk, nat, lj, aux_chol, free_nat in l2_items:
            p_args = [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
            lp_u = lp_u + log_prior_block(nat, lj, blk["dist"], p_args, aux_chol=aux_chol, free_nat=free_nat)

        return param_env, lp_u, lp_h

    def _to_natural_batch(self, draws_u: np.ndarray, draws_h: np.ndarray) -> np.ndarray:
        """
        Single-source-of-truth natural draw conversion: reuses the exact PyTorch `biject_block`
        under `torch.no_grad()` so negative `uniform(-2, 2)`, expression bounds, and all
        custom `@register_bijector` transforms stay 100% consistent with autograd.
        """
        S = draws_u.shape[0]
        p_nat = len(self.par_names)
        if p_nat == 0:
            return np.zeros((S, 0), dtype=np.float64)
        out = np.empty((S, p_nat), dtype=np.float64)
        u_all = torch.as_tensor(draws_u, dtype=torch.float64, device=self.device)
        h_all = torch.as_tensor(draws_h, dtype=torch.float64, device=self.device)

        with torch.no_grad():
            for s in range(S):
                param_env = dict(self.raw_tensors)
                row_chunks: List[np.ndarray] = []
                for blk, a, b, shp in self.h_slices:
                    p_args = (
                        [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
                        if blk["bijector"] == "interval" else []
                    )
                    nat, _, _, _ = biject_block(h_all[s, a:b], blk, shp, p_args)
                    param_env[blk["var"]] = nat
                    row_chunks.append(flatten_fortran_np(nat))
                for blk, a, b, shp in self.u_slices:
                    p_args = (
                        [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
                        if blk["bijector"] == "interval" else []
                    )
                    nat, _, _, _ = biject_block(u_all[s, a:b], blk, shp, p_args)
                    param_env[blk["var"]] = nat
                    row_chunks.append(flatten_fortran_np(nat))
                out[s] = np.concatenate(row_chunks) if row_chunks else np.zeros(0, dtype=np.float64)
        return out

    def _disc_states_list(self, spec_d: Dict[str, Any]) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """Enumerate discrete states for a single Layer 1 discrete block (categorical or multi-column bernoulli)."""
        nc_d = int(spec_d.get("n_cols", 1))
        if spec_d.get("dist") in ("bernoulli", "bern"):
            if nc_d == 1:
                A_t = torch.tensor([[0.0], [1.0]], dtype=torch.float64, device=self.device)
            else:
                C_k = 1 << nc_d
                A_bits = np.array([[(c >> b) & 1 for b in range(nc_d)] for c in range(C_k)], dtype=np.float64)
                A_t = torch.as_tensor(A_bits, dtype=torch.float64, device=self.device)
            states = [A_t[c].view(1, 1, nc_d) for c in range(A_t.shape[0])]
            return states, A_t
        states = [
            torch.tensor([[[c + 1]]], dtype=torch.long, device=self.device)
            for c in range(self.C_classes)
        ]
        return states, None

    def _eval_disc_logp_for_state(
        self,
        spec_d: Dict[str, Any],
        c_idx: int,
        A_t: Optional[torch.Tensor],
        param_env: Dict[str, torch.Tensor],
        l1_tensors: Optional[Dict[str, torch.Tensor]],
        B: int,
    ) -> torch.Tensor:
        """Unified log p(c = c_idx | theta, u) supporting both prob and logit links for bernoulli & categorical."""
        if spec_d.get("dist") in ("bernoulli", "bern"):
            a_c = A_t[c_idx].view(1, 1, -1)
            if spec_d.get("prob_link") == "logit":
                eta_d = eval_ast(
                    spec_d["prob_ast"], param_env, context="unit",
                    l1_tensors=l1_tensors, n_units=B, device=self.device,
                )
                if eta_d.ndim == 2:
                    eta_d = eta_d.unsqueeze(1)
                elif eta_d.ndim == 1:
                    eta_d = eta_d.view(1, 1, -1)
                elif eta_d.ndim == 0:
                    eta_d = eta_d.view(1, 1, 1)
                return (a_c * eta_d - F.softplus(eta_d)).sum(dim=-1)
            pk_t = torch.clamp(
                eval_ast(
                    spec_d["prob_ast"], param_env, context="unit",
                    l1_tensors=l1_tensors, n_units=B, device=self.device,
                ),
                1e-15, 1.0 - 1e-15,
            )
            if pk_t.ndim == 1:
                pk_t = pk_t.view(1, 1, -1)
            elif pk_t.ndim == 0:
                pk_t = pk_t.view(1, 1, 1)
            return (a_c * torch.log(pk_t) + (1.0 - a_c) * torch.log1p(-pk_t)).sum(dim=-1)

        if spec_d.get("prob_link") == "logit":
            l_t = eval_ast(
                spec_d["prob_ast"], param_env, context="unit",
                l1_tensors=l1_tensors, n_units=B, device=self.device,
            )
            if l_t.ndim == 1:
                l_t = l_t.unsqueeze(0)
            log_pi = F.log_softmax(l_t, dim=-1)
            lp_c = log_pi[..., c_idx]
            return lp_c.unsqueeze(1) if lp_c.ndim == 1 else lp_c
        pi_t = eval_ast(
            spec_d["prob_ast"], param_env, context="unit",
            l1_tensors=l1_tensors, n_units=B, device=self.device,
        )
        lp_c = torch.log(torch.clamp(pi_t[..., c_idx], min=1e-15))
        return lp_c.unsqueeze(1) if lp_c.ndim == 1 else lp_c

    def _build_l1_cont_tensors(
        self,
        z_theta: torch.Tensor,
        param_env: Dict[str, torch.Tensor],
        unit_idx: Optional[torch.Tensor] = None,
        disc_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        B = z_theta.shape[0]
        l1_tensors: Dict[str, torch.Tensor] = dict(disc_state) if disc_state else {}
        col_at = 0

        for spec_c in self.l1_cont:
            nc = int(spec_c.get("n_cols", 1))
            dist_c = spec_c.get("dist", "normal")
            z_slice = z_theta[:, :, col_at : col_at + nc]
            col_at += nc

            if dist_c == "multi_normal":
                mu_v = eval_ast(spec_c["mean_ast"], param_env, context="unit", l1_tensors=l1_tensors, n_units=B, device=self.device)
                if spec_c.get("cov_ast") is not None:
                    cov_m = eval_ast(spec_c["cov_ast"], param_env, context="param", device=self.device)
                    L_c = torch.linalg.cholesky(0.5 * (cov_m + cov_m.T) + 1e-9 * torch.eye(nc, dtype=torch.float64, device=self.device))
                else:
                    corr_m = (
                        eval_ast(spec_c["corr_ast"], param_env, context="param", device=self.device)
                        if spec_c.get("corr_ast") is not None
                        else torch.eye(nc, dtype=torch.float64, device=self.device)
                    )
                    L_r = torch.linalg.cholesky(0.5 * (corr_m + corr_m.T) + 1e-9 * torch.eye(nc, dtype=torch.float64, device=self.device))
                    if spec_c.get("sd_ast") is not None:
                        sd_v = eval_ast(spec_c["sd_ast"], param_env, context="param", device=self.device)
                        L_c = sd_v.unsqueeze(-1) * L_r
                    else:
                        L_c = L_r
                l1_tensors[spec_c["var"]] = mu_v.view(1, 1, -1) + torch.matmul(z_slice, L_c.T)
            else:
                mu_k = eval_ast(spec_c["mean_ast"], param_env, context="unit", l1_tensors=l1_tensors, n_units=B, device=self.device)
                sd_k = eval_ast(spec_c["sd_ast"], param_env, context="unit", l1_tensors=l1_tensors, n_units=B, device=self.device)
                if mu_k.ndim == 1 and mu_k.shape[0] == self.n_units:
                    if unit_idx is not None:
                        mu_k = mu_k[unit_idx]
                    mu_k = mu_k.view(B, 1, 1)
                if sd_k.ndim == 1 and sd_k.shape[0] == self.n_units:
                    if unit_idx is not None:
                        sd_k = sd_k[unit_idx]
                    sd_k = sd_k.view(B, 1, 1)
                l1_tensors[spec_c["var"]] = mu_k + sd_k * z_slice

        return l1_tensors

    def _unit_log_joint_cont(
        self,
        z_theta: torch.Tensor,
        param_env: Dict[str, torch.Tensor],
        unit_idx: Optional[torch.Tensor] = None,
        disc_state: Optional[Dict[str, torch.Tensor]] = None,
        disc_spec: Optional[Dict[str, Any]] = None,
        disc_c_idx: Optional[int] = None,
        disc_A_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Q = z_theta.shape[0], z_theta.shape[1]
        l1_tensors = self._build_l1_cont_tensors(z_theta, param_env, unit_idx=unit_idx, disc_state=disc_state)
        ll_total = torch.zeros((B, Q), dtype=torch.float64, device=self.device)

        if disc_spec is not None and disc_c_idx is not None:
            ll_total = ll_total + self._eval_disc_logp_for_state(
                disc_spec, disc_c_idx, disc_A_t, param_env, l1_tensors, B
            )

        for ov in self.outcomes:
            pk = self.outcome_packs[ov["name"]]
            ov_env = dict(pk["env"])
            for pname in param_env:
                if pname not in pk["env"]:
                    ov_env[pname] = param_env[pname]
            if unit_idx is not None:
                sub_obs = {
                    k: (v[unit_idx] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == self.n_units else v)
                    for k, v in ov_env.items()
                }
                vmask = pk["mask"][unit_idx]
            else:
                sub_obs = ov_env
                vmask = pk["mask"]

            y_t = sub_obs[ov["name"]]
            eta_t = eval_ast(
                ov["eta_ast"], sub_obs, context=pk["context"], plate_var=pk["plate"],
                l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=self.device,
            )
            extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
            extra_t = {
                ek: eval_ast(
                    east, sub_obs, context=pk["context"], plate_var=pk["plate"],
                    l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=self.device,
                )
                for ek, east in extra_dict.items()
            }
            ll_elem = outcome_loglik_safe(y_t, eta_t, vmask, ov["dist"], ov["link"], extra_t)
            ll_total = ll_total + ll_elem.sum(dim=2)

        lp_z = -0.5 * (z_theta**2).sum(dim=2) - 0.5 * self.d_theta * _LOG_2PI
        return ll_total + lp_z

    def _solve_unit_modes(
        self,
        param_env_det: Dict[str, torch.Tensor],
        z_init: Optional[torch.Tensor] = None,
        newton_steps: int = 6,
        disc_state: Optional[Dict[str, torch.Tensor]] = None,
        disc_spec: Optional[Dict[str, Any]] = None,
        disc_c_idx: Optional[int] = None,
        disc_A_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (
            torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=self.device)
            if z_init is None
            else z_init.detach().clone()
        )
        if self.d_theta == 1:
            h2_last = None
            converged_early = False
            for _ in range(newton_steps):
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint_cont(
                    z_v.unsqueeze(1), param_env_det,
                    disc_state=disc_state, disc_spec=disc_spec, disc_c_idx=disc_c_idx, disc_A_t=disc_A_t,
                ).squeeze(1)
                g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
                h2_last = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0].detach()
                with torch.no_grad():
                    step = torch.clamp(g.detach() / torch.clamp(-h2_last, min=1e-4), -2.0, 2.0)
                    z = z + step
                    if step.abs().max().item() < 1e-6:
                        converged_early = True
                        break
            if not converged_early or h2_last is None:
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint_cont(
                    z_v.unsqueeze(1), param_env_det,
                    disc_state=disc_state, disc_spec=disc_spec, disc_c_idx=disc_c_idx, disc_A_t=disc_A_t,
                ).squeeze(1)
                g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
                h2_last = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0].detach()
            with torch.no_grad():
                S_z = torch.rsqrt(torch.clamp(-h2_last, min=1e-6)).unsqueeze(-1)
            return z.detach(), S_z.detach()

        H_last = None
        converged_early = False
        for _ in range(newton_steps):
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint_cont(
                z_v.unsqueeze(1), param_env_det,
                disc_state=disc_state, disc_spec=disc_spec, disc_c_idx=disc_c_idx, disc_A_t=disc_A_t,
            ).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h_cols = [
                torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
                for k in range(self.d_theta)
            ]
            H_last = torch.stack(h_cols, dim=-1).detach()
            with torch.no_grad():
                negH = -0.5 * (H_last + H_last.transpose(1, 2))
                evals, evecs = torch.linalg.eigh(negH)
                inv_e = 1.0 / torch.clamp(evals, min=1e-4)
                step = torch.einsum("nij,nj,nkj,nk->ni", evecs, inv_e, evecs, g.detach())
                step = torch.clamp(step, -2.0, 2.0)
                z = z + step
                if step.abs().max().item() < 1e-6:
                    converged_early = True
                    break

        if not converged_early or H_last is None:
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint_cont(
                z_v.unsqueeze(1), param_env_det,
                disc_state=disc_state, disc_spec=disc_spec, disc_c_idx=disc_c_idx, disc_A_t=disc_A_t,
            ).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h_cols = [
                torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
                for k in range(self.d_theta)
            ]
            H_last = torch.stack(h_cols, dim=-1).detach()
        with torch.no_grad():
            negH = -0.5 * (H_last + H_last.transpose(1, 2))
            evals, evecs = torch.linalg.eigh(negH)
            negH_pd = torch.einsum("nij,nj,nkj->nik", evecs, torch.clamp(evals, min=1e-5), evecs)
            eye_d = torch.eye(self.d_theta, dtype=torch.float64, device=self.device).unsqueeze(0)
            L = torch.linalg.cholesky(negH_pd)
            Linv = torch.linalg.solve_triangular(L, eye_d.expand_as(L), upper=False)
            S_z = Linv.transpose(1, 2)
        return z.detach(), S_z.detach()

    def eval_neg_log_post(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
        need_grad: bool = True,
        newton_steps: int = 6,
    ) -> Tuple[float, np.ndarray, np.ndarray, Any]:
        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.q_u > 0)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.dim_h > 0)

        param_env, lp_u, lp_h = self._unpack_env(u_t, h_t)
        z_hat_out = z_cache

        if self.d_theta > 0 and self.C_classes == 1:
            if self.Z_t is None:
                raise RuntimeError(f"cvb() quadrature Layer 1 requires d_theta <= 3 (got {self.d_theta}); use iwvi().")
            p_det = {k: v.detach() for k, v in param_env.items()}
            z_hat, S_z = self._solve_unit_modes(p_det, z_init=z_cache, newton_steps=newton_steps)
            z_hat_out = z_hat
            log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
            z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
            lj_grid = self._unit_log_joint_cont(z_grid, param_env)
            log_terms = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
            unit_mll = torch.logsumexp(log_terms, dim=1)
            total_ll = torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll)).sum()

        elif self.d_theta > 0 and self.C_classes > 1:
            if self.Z_t is None:
                raise RuntimeError(f"cvb() hybrid Layer 1 requires d_theta <= 3 (got {self.d_theta}); use jaba::gibbs().")
            spec_d = self.l1_disc[0]
            d_var = spec_d["var"]
            states, A_t = self._disc_states_list(spec_d)
            p_det = {k: v.detach() for k, v in param_env.items()}
            z_cache_list = z_cache if isinstance(z_cache, list) and len(z_cache) == len(states) else [None] * len(states)
            z_out_list: List[torch.Tensor] = []
            mll_cols: List[torch.Tensor] = []
            for c_idx, c_val in enumerate(states):
                ds = {d_var: c_val}
                z_hat_c, S_z_c = self._solve_unit_modes(
                    p_det, z_init=z_cache_list[c_idx], newton_steps=newton_steps,
                    disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                )
                z_out_list.append(z_hat_c)
                log_det_S = torch.log(torch.diagonal(S_z_c, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat_c.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z_c, self.Z_t)
                lj_grid = self._unit_log_joint_cont(
                    z_grid, param_env, disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                )
                log_terms = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
                mll_cols.append(torch.logsumexp(log_terms, dim=1))
            z_hat_out = z_out_list
            unit_mll = torch.logsumexp(torch.stack(mll_cols, dim=1), dim=1)
            total_ll = torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll)).sum()

        elif self.C_classes > 1:
            # Unified discrete Layer 1 path (supports prob AND logit links for both categorical & bernoulli!)
            spec_d = self.l1_disc[0]
            d_var = spec_d["var"]
            states, A_t = self._disc_states_list(spec_d)
            C_k = len(states)
            c_grid = torch.cat(states, dim=1)  # [1, C, K or 1]
            lp_cols = [
                self._eval_disc_logp_for_state(spec_d, c_idx, A_t, param_env, None, self.n_units).reshape(-1)
                for c_idx in range(C_k)
            ]
            # Broadcast each column to [N] or [1] cleanly
            max_len = max(col.numel() for col in lp_cols)
            log_pi = torch.stack(
                [col.expand(max_len) if col.numel() == 1 else col for col in lp_cols],
                dim=1,
            )  # [N or 1, C]

            l1_tensors = {d_var: c_grid}
            ll_mat = torch.zeros((self.n_units, C_k), dtype=torch.float64, device=self.device)
            for ov in self.outcomes:
                pk = self.outcome_packs[ov["name"]]
                ov_env = dict(pk["env"])
                for pname in param_env:
                    if pname not in pk["env"]:
                        ov_env[pname] = param_env[pname]
                y_t = ov_env[ov["name"]]
                eta_t = eval_ast(
                    ov["eta_ast"], ov_env, context=pk["context"], plate_var=pk["plate"],
                    l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, ov_env, context=pk["context"], plate_var=pk["plate"],
                        l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                ll_mat = ll_mat + ll_elem.sum(dim=2)
            unit_mll = torch.logsumexp(ll_mat + log_pi, dim=1)
            total_ll = torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll)).sum()

        else:
            total_ll = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            for ov in self.outcomes:
                pk = self.outcome_packs[ov["name"]]
                ov_env = dict(pk["env"])
                for pname in param_env:
                    ov_env[pname] = param_env[pname]
                y_t = ov_env[ov["name"]]
                eta_t = eval_ast(
                    ov["eta_ast"], ov_env, context="unit", plate_var=None,
                    l1_tensors=None, n_units=self.n_units, r_max=1, device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, ov_env, context="unit", plate_var=None,
                        l1_tensors=None, n_units=self.n_units, r_max=1, device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                total_ll = total_ll + ll_elem.sum()

        neg_lp = -(total_ll + lp_u + lp_h)
        if not need_grad:
            return float(neg_lp.item()), np.zeros(self.q_u), np.zeros(self.dim_h), z_hat_out

        targets = []
        if self.q_u > 0:
            targets.append(u_t)
        if self.dim_h > 0:
            targets.append(h_t)
        grads = torch.autograd.grad(neg_lp, targets, allow_unused=True) if targets else ()
        g_idx = 0
        if self.q_u > 0:
            gu = np.zeros(self.q_u) if grads[g_idx] is None else grads[g_idx].detach().cpu().numpy()
            g_idx += 1
        else:
            gu = np.zeros(0)
        if self.dim_h > 0:
            gh = np.zeros(self.dim_h) if grads[g_idx] is None else grads[g_idx].detach().cpu().numpy()
        else:
            gh = np.zeros(0)
        return float(neg_lp.item()), gu.astype(np.float64), gh.astype(np.float64), z_hat_out

    def _compute_unit_scores(
        self, u_np: np.ndarray, h_np: np.ndarray, z_cache: Any
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.d_theta <= 0 or self.Z_t is None:
            return None, None
        u_t = torch.as_tensor(u_np, dtype=torch.float64, device=self.device)
        h_t = torch.as_tensor(h_np, dtype=torch.float64, device=self.device)
        param_env, _, _ = self._unpack_env(u_t, h_t)

        if self.C_classes == 1:
            z_hat, S_z = self._solve_unit_modes(param_env, z_init=z_cache)
            with torch.no_grad():
                log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
                lj_grid = self._unit_log_joint_cont(z_grid, param_env)
                lw = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
                w_post = torch.softmax(lw, dim=1)
                l1_nat = self._build_l1_cont_tensors(z_grid, param_env)
                means, sds = [], []
                for spec_c in self.l1_cont:
                    th_v = l1_nat[spec_c["var"]]
                    for cc in range(th_v.shape[2]):
                        th_k = th_v[:, :, cc]
                        eap = (w_post * th_k).sum(dim=1)
                        var = (w_post * (th_k - eap.unsqueeze(1)) ** 2).sum(dim=1).clamp(min=0.0)
                        means.append(eap.cpu().numpy())
                        sds.append(torch.sqrt(var).cpu().numpy())
                return np.column_stack(means), np.column_stack(sds)

        spec_d = self.l1_disc[0]
        d_var = spec_d["var"]
        states, A_t = self._disc_states_list(spec_d)
        z_cache_list = z_cache if isinstance(z_cache, list) and len(z_cache) == len(states) else [None] * len(states)
        lw_all: List[torch.Tensor] = []
        th_all: List[torch.Tensor] = []
        for c_idx, c_val in enumerate(states):
            ds = {d_var: c_val}
            z_hat_c, S_z_c = self._solve_unit_modes(
                param_env, z_init=z_cache_list[c_idx],
                disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
            )
            with torch.no_grad():
                log_det_S = torch.log(torch.diagonal(S_z_c, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat_c.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z_c, self.Z_t)
                lj_grid = self._unit_log_joint_cont(
                    z_grid, param_env, disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                )
                lw_all.append(lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1))
                l1_nat = self._build_l1_cont_tensors(z_grid, param_env, disc_state=ds)
                th_all.append(torch.cat([l1_nat[sc["var"]] for sc in self.l1_cont], dim=2))
        with torch.no_grad():
            lw_cat = torch.cat(lw_all, dim=1)
            th_cat = torch.cat(th_all, dim=1)
            w_post = torch.softmax(lw_cat, dim=1)
            means, sds = [], []
            for k in range(th_cat.shape[2]):
                th_k = th_cat[:, :, k]
                eap = (w_post * th_k).sum(dim=1)
                var = (w_post * (th_k - eap.unsqueeze(1)) ** 2).sum(dim=1).clamp(min=0.0)
                means.append(eap.cpu().numpy())
                sds.append(torch.sqrt(var).cpu().numpy())
            return np.column_stack(means), np.column_stack(sds)

    def _hessian_u(self, u: np.ndarray, h: np.ndarray, z_cache: Any) -> np.ndarray:
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)
        _, g0, _, z_ref = self.eval_neg_log_post(u, h, z_cache=z_cache, need_grad=True, newton_steps=2)

        def grad_u(u_vec: np.ndarray) -> np.ndarray:
            _, gu, _, _ = self.eval_neg_log_post(u_vec, h, z_cache=z_ref, need_grad=True, newton_steps=2)
            return gu

        return eval_colored_hessian(grad_u, u, self.hess_rows, self.hess_cols, self.color_groups, g0=g0)

    def _assemble_colored_matvec(self, matvec_fn: Callable[[torch.Tensor], torch.Tensor]) -> np.ndarray:
        """Reconstruct symmetric [q_u, q_u] matrix via Distance-2 colored matrix-vector products."""
        q = self.q_u
        if q == 0:
            return np.zeros((0, 0), dtype=np.float64)
        adj: List[set[int]] = [set([i]) for i in range(q)]
        for r, c in zip(self.hess_rows, self.hess_cols):
            ri, ci = int(r), int(c)
            if 0 <= ri < q and 0 <= ci < q:
                adj[ri].add(ci)
                adj[ci].add(ri)
        H = np.zeros((q, q), dtype=np.float64)
        for grp in self.color_groups:
            v = torch.zeros(q, dtype=torch.float64, device=self.device)
            v[grp] = 1.0
            col = matvec_fn(v).detach().cpu().numpy()
            for j in grp:
                ji = int(j)
                for r in adj[ji]:
                    H[r, ji] = col[r]
        return 0.5 * (H + H.T)

    @staticmethod
    def _double_reverse_jvp(
        out: torch.Tensor,
        u_t: torch.Tensor,
        v: torch.Tensor,
        g_u_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Exact matrix-free Jv using pure reverse-mode double-VJP (no torch.func.jacfwd)."""
        if g_u_cache is None:
            w_dummy = torch.zeros_like(out, requires_grad=True)
            g_u = torch.autograd.grad(
                (out * w_dummy).sum(), u_t, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if g_u is None:
                return torch.zeros_like(out)
        else:
            w_dummy, g_u = g_u_cache
            if g_u is None:
                return torch.zeros_like(out)
        jv = torch.autograd.grad((g_u * v).sum(), w_dummy, retain_graph=True, allow_unused=True)[0]
        return torch.zeros_like(out) if jv is None else jv

    def _prepare_double_reverse(self, out: torch.Tensor, u_t: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        w_dummy = torch.zeros_like(out, requires_grad=True)
        g_u = torch.autograd.grad(
            (out * w_dummy).sum(), u_t, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        return w_dummy, g_u

    def _prior_hessian_u(self, u: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Exact colored prior Hessian -d^2 log p(u | h) / du^2."""
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)
        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone()
        _, lp_u, _ = self._unpack_env(u_t, h_t)
        g_prior = torch.autograd.grad(-lp_u, u_t, create_graph=True, allow_unused=True)[0]
        if g_prior is None:
            return np.zeros((self.q_u, self.q_u), dtype=np.float64)

        def mv(v: torch.Tensor) -> torch.Tensor:
            hv = torch.autograd.grad((g_prior * v).sum(), u_t, retain_graph=True, allow_unused=True)[0]
            return torch.zeros_like(u_t) if hv is None else hv

        return self._assemble_colored_matvec(mv)

    def _freeze_layer1_posterior(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
    ) -> Dict[str, Any]:
        """Freeze Layer 1 adaptive quadrature grid / discrete states and posterior weights r_{is}."""
        u_det = torch.as_tensor(u, dtype=torch.float64, device=self.device)
        h_det = torch.as_tensor(h, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            param_det, _, _ = self._unpack_env(u_det, h_det)
        obs_f = self.has_obs_unit.to(torch.float64)

        if self.d_theta > 0 and self.C_classes == 1:
            if self.Z_t is None:
                raise RuntimeError(f"cvb() quadrature Layer 1 requires d_theta <= 3 (got {self.d_theta}).")
            z_hat, S_z = self._solve_unit_modes(param_det, z_init=z_cache, newton_steps=4)
            with torch.no_grad():
                log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
                lj_grid = self._unit_log_joint_cont(z_grid, param_det)
                lw = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
                r_post = torch.softmax(lw, dim=1) * obs_f.unsqueeze(1)
            return {"mode": "cont", "z_grid": z_grid.detach(), "r_post": r_post.detach()}

        if self.d_theta > 0 and self.C_classes > 1:
            if self.Z_t is None:
                raise RuntimeError(f"cvb() hybrid Layer 1 requires d_theta <= 3 (got {self.d_theta}).")
            spec_d = self.l1_disc[0]
            d_var = spec_d["var"]
            states, A_t = self._disc_states_list(spec_d)
            z_cache_list = z_cache if isinstance(z_cache, list) and len(z_cache) == len(states) else [None] * len(states)
            z_grids: List[torch.Tensor] = []
            lw_cols: List[torch.Tensor] = []
            for c_idx, c_val in enumerate(states):
                ds = {d_var: c_val}
                z_hat_c, S_z_c = self._solve_unit_modes(
                    param_det, z_init=z_cache_list[c_idx], newton_steps=4,
                    disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                )
                with torch.no_grad():
                    log_det_S = torch.log(torch.diagonal(S_z_c, dim1=1, dim2=2)).sum(dim=1)
                    zg_c = z_hat_c.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z_c, self.Z_t)
                    lj_c = self._unit_log_joint_cont(
                        zg_c, param_det, disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                    )
                    lw_cols.append(lj_c + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1))
                    z_grids.append(zg_c.detach())
            with torch.no_grad():
                lw_all = torch.cat(lw_cols, dim=1)
                r_post = torch.softmax(lw_all, dim=1) * obs_f.unsqueeze(1)
            return {
                "mode": "hybrid", "spec_d": spec_d, "states": states, "A_t": A_t,
                "z_grids": z_grids, "r_post": r_post.detach(),
            }

        if self.C_classes > 1:
            spec_d = self.l1_disc[0]
            d_var = spec_d["var"]
            states, A_t = self._disc_states_list(spec_d)
            C_k = len(states)
            c_grid = torch.cat(states, dim=1)
            with torch.no_grad():
                lp_cols = [
                    self._eval_disc_logp_for_state(spec_d, c_idx, A_t, param_det, None, self.n_units).reshape(-1)
                    for c_idx in range(C_k)
                ]
                max_len = max(col.numel() for col in lp_cols)
                log_pi = torch.stack(
                    [col.expand(max_len) if col.numel() == 1 else col for col in lp_cols], dim=1
                )
                l1_tensors = {d_var: c_grid}
                ll_mat = torch.zeros((self.n_units, C_k), dtype=torch.float64, device=self.device)
                for ov in self.outcomes:
                    pk = self.outcome_packs[ov["name"]]
                    ov_env = dict(pk["env"])
                    for pname in param_det:
                        if pname not in pk["env"]:
                            ov_env[pname] = param_det[pname]
                    y_t = ov_env[ov["name"]]
                    eta_t = eval_ast(
                        ov["eta_ast"], ov_env, context=pk["context"], plate_var=pk["plate"],
                        l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                    )
                    extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                    extra_t = {
                        ek: eval_ast(
                            east, ov_env, context=pk["context"], plate_var=pk["plate"],
                            l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                        )
                        for ek, east in extra_dict.items()
                    }
                    ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                    ll_mat = ll_mat + ll_elem.sum(dim=2)
                r_post = torch.softmax(ll_mat + log_pi, dim=1) * obs_f.unsqueeze(1)
            return {
                "mode": "disc", "spec_d": spec_d, "states": states, "A_t": A_t,
                "c_grid": c_grid, "r_post": r_post.detach(),
            }

        return {"mode": "none", "r_post": obs_f.unsqueeze(1)}

    def _ggn_or_louis_u(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
        use_louis: bool = True,
        louis_gamma: float = 1.0,
    ) -> np.ndarray:
        """Matrix-free colored Head-Space GGN or Louis-GGN curvature at (u, h)."""
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)

        frozen = self._freeze_layer1_posterior(u, h, z_cache=z_cache)
        mode = frozen["mode"]
        r_post: torch.Tensor = frozen["r_post"]  # [N, S]
        obs_f = self.has_obs_unit.to(torch.float64)

        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone()
        param_env, lp_u, _ = self._unpack_env(u_t, h_t)

        # Build list of (r_slice [N, S_c], l1_tensors_or_None, disc_lp [N, S_c] or None, context_override)
        slices: List[Dict[str, Any]] = []
        if mode == "cont":
            l1_t = self._build_l1_cont_tensors(frozen["z_grid"], param_env)
            slices.append({"r": r_post, "l1": l1_t, "disc_lp": None, "no_l1": False})
        elif mode == "hybrid":
            spec_d = frozen["spec_d"]
            d_var = spec_d["var"]
            states = frozen["states"]
            A_t = frozen["A_t"]
            Q = frozen["z_grids"][0].shape[1]
            for c_idx, c_val in enumerate(states):
                ds = {d_var: c_val}
                l1_t = self._build_l1_cont_tensors(frozen["z_grids"][c_idx], param_env, disc_state=ds)
                disc_lp = self._eval_disc_logp_for_state(spec_d, c_idx, A_t, param_env, l1_t, self.n_units)
                if disc_lp.ndim == 1:
                    disc_lp = disc_lp.unsqueeze(1)
                if disc_lp.shape[0] == 1:
                    disc_lp = disc_lp.expand(self.n_units, -1)
                if disc_lp.shape[1] == 1:
                    disc_lp = disc_lp.expand(-1, Q)
                slices.append({
                    "r": r_post[:, c_idx * Q : (c_idx + 1) * Q],
                    "l1": l1_t,
                    "disc_lp": disc_lp,
                    "no_l1": False,
                })
        elif mode == "disc":
            spec_d = frozen["spec_d"]
            d_var = spec_d["var"]
            states = frozen["states"]
            A_t = frozen["A_t"]
            C_k = len(states)
            lp_cols = [
                self._eval_disc_logp_for_state(spec_d, c_idx, A_t, param_env, None, self.n_units).reshape(-1)
                for c_idx in range(C_k)
            ]
            log_pi = torch.stack(
                [col.expand(self.n_units) if col.numel() == 1 else col for col in lp_cols], dim=1
            )  # [N, C]
            slices.append({
                "r": r_post,
                "l1": {d_var: frozen["c_grid"]},
                "disc_lp": log_pi,
                "no_l1": False,
            })
        else:
            slices.append({"r": r_post, "l1": None, "disc_lp": None, "no_l1": True})

        # Prior + discrete prior Hessian terms
        neg_prior_plus_disc = -lp_u
        ll_state_blocks: List[torch.Tensor] = []
        head_terms: List[Dict[str, Any]] = []

        for sl in slices:
            r_sl: torch.Tensor = sl["r"]  # [N, S_sl]
            S_sl = r_sl.shape[1]
            ll_sl = torch.zeros((self.n_units, S_sl), dtype=torch.float64, device=self.device)
            if sl["disc_lp"] is not None:
                neg_prior_plus_disc = neg_prior_plus_disc - (r_sl * sl["disc_lp"]).sum()
                ll_sl = ll_sl + sl["disc_lp"]

            for ov in self.outcomes:
                pk = self.outcome_packs[ov["name"]]
                ov_env = dict(pk["env"])
                for pname in param_env:
                    if sl["no_l1"] or pname not in pk["env"]:
                        ov_env[pname] = param_env[pname]
                y_t = ov_env[ov["name"]]
                ctx = "unit" if sl["no_l1"] else pk["context"]
                pv = None if sl["no_l1"] else pk["plate"]
                rmax = 1 if sl["no_l1"] else pk["r_max"]

                eta_t = eval_ast(
                    ov["eta_ast"], ov_env, context=ctx, plate_var=pv,
                    l1_tensors=sl["l1"], n_units=self.n_units, r_max=rmax, device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, ov_env, context=ctx, plate_var=pv,
                        l1_tensors=sl["l1"], n_units=self.n_units, r_max=rmax, device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                if sl["no_l1"]:
                    ll_sl = ll_sl + ll_elem.reshape(self.n_units, 1)
                else:
                    ll_sl = ll_sl + ll_elem.sum(dim=2)

                # Build head-space curvature operator for this outcome slice
                r_b = r_sl.reshape(self.n_units) if sl["no_l1"] else r_sl.unsqueeze(2)
                if ov["dist"] in ("bernoulli_3pl", "bernoulli_4pl"):
                    eta_s = torch.where(pk["mask"], eta_t, torch.zeros_like(eta_t))
                    g_s = torch.clamp(torch.where(pk["mask"], extra_t["g"], torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
                    if ov["dist"] == "bernoulli_3pl":
                        p_u = torch.clamp(g_s + (1.0 - g_s) * torch.sigmoid(eta_s), 1e-12, 1.0 - 1e-12)
                    else:
                        u_s = torch.clamp(torch.where(pk["mask"], extra_t["u"], torch.full_like(eta_s, 0.9)), 1e-12, 1.0 - 1e-12)
                        p_u = torch.clamp(g_s + (u_s - g_s) * torch.sigmoid(eta_s), 1e-12, 1.0 - 1e-12)
                    if p_u.requires_grad:
                        p_det = p_u.detach()
                        w_p = (r_b * pk["mask"].to(torch.float64) / torch.clamp(p_det * (1.0 - p_det), min=1e-12)).detach()
                        head_terms.append({
                            "kind": "diag",
                            "tensor": p_u,
                            "weight": w_p,
                            "cache": self._prepare_double_reverse(p_u, u_t),
                        })
                else:
                    active_keys: List[str] = []
                    heads_u: List[torch.Tensor] = []
                    if eta_t.requires_grad:
                        active_keys.append("__eta__")
                        heads_u.append(eta_t)
                    for ek in sorted(extra_t):
                        if extra_t[ek].requires_grad:
                            active_keys.append(ek)
                            heads_u.append(extra_t[ek])
                    if not heads_u:
                        continue

                    if len(heads_u) == 1 and active_keys[0] == "__eta__":
                        eta_det = eta_t.detach().requires_grad_(True)
                        extra_det = {ek: ev.detach() for ek, ev in extra_t.items()}
                        ll_d = outcome_loglik_safe(y_t, eta_det, pk["mask"], ov["dist"], ov["link"], extra_det)
                        loss_d = -(r_b * ll_d).sum()
                        g_eta = torch.autograd.grad(loss_d, eta_det, create_graph=True)[0]
                        h_eta = torch.autograd.grad(g_eta.sum(), eta_det, create_graph=False)[0]
                        w_eta = torch.clamp(h_eta.detach(), min=0.0)
                        head_terms.append({
                            "kind": "diag",
                            "tensor": eta_t,
                            "weight": w_eta,
                            "cache": self._prepare_double_reverse(eta_t, u_t),
                        })
                    else:
                        heads_det = [t.detach().requires_grad_(True) for t in heads_u]
                        det_map = dict(zip(active_keys, heads_det))
                        eta_d = det_map.get("__eta__", eta_t.detach())
                        extra_d = {ek: det_map.get(ek, extra_t[ek].detach()) for ek in extra_t}
                        ll_d = outcome_loglik_safe(y_t, eta_d, pk["mask"], ov["dist"], ov["link"], extra_d)
                        loss_d = -(r_b * ll_d).sum()
                        g_heads = torch.autograd.grad(loss_d, heads_det, create_graph=True, allow_unused=True)
                        head_terms.append({
                            "kind": "multi",
                            "heads_u": heads_u,
                            "heads_det": heads_det,
                            "g_heads": g_heads,
                            "caches": [self._prepare_double_reverse(hu, u_t) for hu in heads_u],
                        })

            ll_state_blocks.append(ll_sl * obs_f.unsqueeze(1))

        g_prior_disc = torch.autograd.grad(neg_prior_plus_disc, u_t, create_graph=True, allow_unused=True)[0]

        ll_unit_state = torch.cat(ll_state_blocks, dim=1)  # [N, S_total]
        do_louis = bool(use_louis and (abs(float(louis_gamma)) > 0.0) and ll_unit_state.shape[1] > 1 and ll_unit_state.requires_grad)
        ll_cache = self._prepare_double_reverse(ll_unit_state, u_t) if do_louis else None

        def matvec(v: torch.Tensor) -> torch.Tensor:
            out_v = torch.zeros_like(u_t)
            if g_prior_disc is not None:
                hv = torch.autograd.grad((g_prior_disc * v).sum(), u_t, retain_graph=True, allow_unused=True)[0]
                if hv is not None:
                    out_v = out_v + hv
            for ht in head_terms:
                if ht["kind"] == "diag":
                    jv = self._double_reverse_jvp(ht["tensor"], u_t, v, g_u_cache=ht["cache"])
                    wj = (ht["weight"] * jv).detach()
                    pb = torch.autograd.grad((wj * ht["tensor"]).sum(), u_t, retain_graph=True, allow_unused=True)[0]
                    if pb is not None:
                        out_v = out_v + pb
                else:
                    d_heads = [
                        self._double_reverse_jvp(hu, u_t, v, g_u_cache=cc)
                        for hu, cc in zip(ht["heads_u"], ht["caches"])
                    ]
                    dot_terms = [
                        (gk * dk).sum()
                        for gk, dk in zip(ht["g_heads"], d_heads)
                        if gk is not None
                    ]
                    if dot_terms:
                        hvp_heads = torch.autograd.grad(
                            sum(dot_terms), ht["heads_det"], retain_graph=True, allow_unused=True
                        )
                        pb_scalar = sum(
                            (hv_k.detach() * hu).sum()
                            for hv_k, hu in zip(hvp_heads, ht["heads_u"])
                            if hv_k is not None
                        )
                        if isinstance(pb_scalar, torch.Tensor):
                            pb = torch.autograd.grad(pb_scalar, u_t, retain_graph=True, allow_unused=True)[0]
                            if pb is not None:
                                out_v = out_v + pb
            if do_louis and ll_cache is not None:
                d_ll = self._double_reverse_jvp(ll_unit_state, u_t, v, g_u_cache=ll_cache)
                centered = d_ll - (r_post * d_ll).sum(dim=1, keepdim=True)
                w_im = (r_post * centered).detach()
                im_v = torch.autograd.grad((w_im * ll_unit_state).sum(), u_t, retain_graph=True, allow_unused=True)[0]
                if im_v is not None:
                    out_v = out_v - float(louis_gamma) * im_v
            return out_v

        return self._assemble_colored_matvec(matvec)

    def _simulate_outcome_y(
        self,
        eta: torch.Tensor,
        mask: torch.Tensor,
        dist: str,
        link: str,
        extra: Dict[str, torch.Tensor],
        rng: np.random.Generator,
        gen: torch.Generator,
    ) -> torch.Tensor:
        """Sample synthetic response y ~ p(y | eta, extra) for parametric Fisher MC."""
        eta_s = torch.where(mask, eta, torch.zeros_like(eta))
        if dist in ("bernoulli", "bern"):
            if link == "logit":
                p = torch.sigmoid(eta_s)
            elif link == "probit":
                p = torch.special.ndtr(eta_s)
            elif link == "cloglog":
                ec = torch.exp(torch.clamp(eta_s, -30.0, 20.0))
                p = torch.clamp(-torch.expm1(-ec), 1e-12, 1.0 - 1e-12)
            else:
                p = torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
            return torch.bernoulli(torch.clamp(p, 0.0, 1.0), generator=gen)
        if dist == "bernoulli_3pl":
            g_s = torch.clamp(torch.where(mask, extra["g"], torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
            p = torch.clamp(g_s + (1.0 - g_s) * torch.sigmoid(eta_s), 0.0, 1.0)
            return torch.bernoulli(p, generator=gen)
        if dist == "bernoulli_4pl":
            g_s = torch.clamp(torch.where(mask, extra["g"], torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
            u_s = torch.clamp(torch.where(mask, extra["u"], torch.full_like(eta_s, 0.9)), 1e-12, 1.0 - 1e-12)
            p = torch.clamp(g_s + (u_s - g_s) * torch.sigmoid(eta_s), 0.0, 1.0)
            return torch.bernoulli(p, generator=gen)
        if dist == "normal":
            sd_s = torch.clamp(torch.where(mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
            return eta_s + sd_s * torch.randn(eta_s.shape, generator=gen, dtype=torch.float64, device=self.device)
        if dist == "lognormal":
            sd_s = torch.clamp(torch.where(mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
            return torch.exp(eta_s + sd_s * torch.randn(eta_s.shape, generator=gen, dtype=torch.float64, device=self.device))
        if dist == "poisson":
            lam = torch.exp(torch.clamp(eta_s, -20.0, 15.0)) if link == "log" else torch.clamp(eta_s, 1e-8, 1e6)
            return torch.poisson(lam, generator=gen)
        if dist in ("binomial", "binom"):
            n_np = np.maximum(1, np.rint(torch.where(mask, extra["size"].to(torch.float64), torch.ones_like(eta_s)).cpu().numpy()).astype(np.int64))
            p_t = torch.sigmoid(eta_s) if link == "logit" else torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
            p_np = np.clip(p_t.cpu().numpy(), 0.0, 1.0)
            return torch.as_tensor(rng.binomial(n_np, p_np).astype(np.float64), dtype=torch.float64, device=self.device)
        if dist in ("ordered_logistic", "ordlogit", "ordered_probit", "ordprobit"):
            cut = extra["cut"]
            while cut.ndim < eta_s.ndim + 1:
                cut = cut.unsqueeze(0)
            e_b, c_b = torch.broadcast_tensors(eta_s.unsqueeze(-1), cut)
            cdf = torch.sigmoid(c_b - e_b) if dist in ("ordered_logistic", "ordlogit") else torch.special.ndtr(c_b - e_b)
            u_r = torch.rand(eta_s.shape, generator=gen, dtype=torch.float64, device=self.device).unsqueeze(-1)
            return (1 + (u_r > cdf).sum(dim=-1)).to(torch.float64)
        if dist in ("partial_credit", "pcm", "gpcm"):
            cut = extra["cut"]
            while cut.ndim < eta_s.ndim + 1:
                cut = cut.unsqueeze(0)
            e_b, c_b = torch.broadcast_tensors(eta_s.unsqueeze(-1), cut)
            disc_t = extra.get("disc")
            if disc_t is not None:
                d_s = disc_t if disc_t.ndim == eta_s.ndim + 1 else disc_t.unsqueeze(-1)
                st = d_s * (e_b - c_b)
            else:
                st = e_b - c_b
            zeros = torch.zeros_like(st[..., :1])
            probs = torch.softmax(torch.cat([zeros, torch.cumsum(st, dim=-1)], dim=-1), dim=-1)
            cdf = torch.cumsum(probs, dim=-1)
            u_r = torch.rand(eta_s.shape, generator=gen, dtype=torch.float64, device=self.device).unsqueeze(-1)
            return (1 + (u_r > cdf[..., :-1]).sum(dim=-1)).to(torch.float64)
        if dist in ("categorical", "cat"):
            probs = torch.softmax(eta_s, dim=-1) if link == "logit" else torch.clamp(eta_s, min=1e-12)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            cdf = torch.cumsum(probs, dim=-1)
            u_r = torch.rand(probs.shape[:-1], generator=gen, dtype=torch.float64, device=self.device).unsqueeze(-1)
            return (1 + (u_r > cdf[..., :-1]).sum(dim=-1)).to(torch.float64)
        if dist in ("negative_binomial", "neg_binomial"):
            mu = torch.exp(torch.clamp(eta_s, -20.0, 15.0)) if link == "log" else torch.clamp(eta_s, 1e-8, 1e6)
            phi_raw = extra.get("phi", extra.get("size"))
            phi_s = torch.clamp(torch.where(mask, phi_raw, torch.ones_like(eta_s)), min=1e-6)
            mu_np = mu.cpu().numpy()
            phi_np = phi_s.cpu().numpy()
            lam_np = rng.gamma(phi_np, mu_np / phi_np)
            return torch.as_tensor(rng.poisson(np.clip(lam_np, 0.0, 1e9)).astype(np.float64), dtype=torch.float64, device=self.device)
        if dist in ("exponential", "exp"):
            rate = torch.exp(torch.clamp(eta_s, -20.0, 20.0)) if link == "log" else torch.clamp(eta_s, min=1e-12)
            u_r = torch.clamp(torch.rand(eta_s.shape, generator=gen, dtype=torch.float64, device=self.device), 1e-12, 1.0 - 1e-12)
            return -torch.log1p(-u_r) / rate
        if dist == "gamma":
            shape_s = torch.clamp(torch.where(mask, extra["shape"], torch.ones_like(eta_s)), min=1e-6)
            if link == "log":
                scale_s = torch.exp(torch.clamp(eta_s, -20.0, 20.0)) / shape_s
            else:
                rate_s = torch.clamp(extra["rate"] if "rate" in extra else shape_s / torch.clamp(eta_s, min=1e-12), min=1e-12)
                scale_s = 1.0 / rate_s
            return torch.as_tensor(rng.gamma(shape_s.cpu().numpy(), scale_s.cpu().numpy()), dtype=torch.float64, device=self.device)
        if dist == "beta":
            phi_s = torch.clamp(torch.where(mask, extra["phi"], torch.full_like(eta_s, 2.0)), min=1e-6)
            mu = torch.sigmoid(eta_s) if link == "logit" else torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
            a_np = np.clip((mu * phi_s).cpu().numpy(), 1e-6, 1e6)
            b_np = np.clip(((1.0 - mu) * phi_s).cpu().numpy(), 1e-6, 1e6)
            return torch.as_tensor(rng.beta(a_np, b_np), dtype=torch.float64, device=self.device)
        if dist in ("student_t", "t"):
            df_s = torch.clamp(torch.where(mask, extra["df"], torch.full_like(eta_s, 3.0)), min=1e-3)
            sd_s = torch.clamp(torch.where(mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
            t_np = rng.standard_t(df_s.cpu().numpy())
            return eta_s + sd_s * torch.as_tensor(t_np, dtype=torch.float64, device=self.device)
        raise ValueError(f"fisher_mc does not support outcome distribution '{dist}'.")

    def _eval_unit_mll_vector(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        y_override: Dict[str, torch.Tensor],
        z_init: Any = None,
    ) -> torch.Tensor:
        """Evaluate per-unit marginal log-likelihood vector [N] with synthetic outcome override."""
        param_env, _, _ = self._unpack_env(u_t, h_t)
        p_det = {k: v.detach() for k, v in param_env.items()}
        orig_y = {ov["name"]: self.outcome_packs[ov["name"]]["env"][ov["name"]] for ov in self.outcomes}
        try:
            for nm, yt in y_override.items():
                self.outcome_packs[nm]["env"][nm] = yt

            if self.d_theta > 0 and self.C_classes == 1:
                z_hat, S_z = self._solve_unit_modes(p_det, z_init=z_init, newton_steps=4)
                log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
                lj_grid = self._unit_log_joint_cont(z_grid, param_env)
                log_terms = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
                unit_mll = torch.logsumexp(log_terms, dim=1)
                return torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll))

            if self.d_theta > 0 and self.C_classes > 1:
                spec_d = self.l1_disc[0]
                d_var = spec_d["var"]
                states, A_t = self._disc_states_list(spec_d)
                mll_cols: List[torch.Tensor] = []
                for c_idx, c_val in enumerate(states):
                    ds = {d_var: c_val}
                    z_hat_c, S_z_c = self._solve_unit_modes(
                        p_det, z_init=None, newton_steps=4,
                        disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                    )
                    log_det_S = torch.log(torch.diagonal(S_z_c, dim1=1, dim2=2)).sum(dim=1)
                    z_grid = z_hat_c.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z_c, self.Z_t)
                    lj_grid = self._unit_log_joint_cont(
                        z_grid, param_env, disc_state=ds, disc_spec=spec_d, disc_c_idx=c_idx, disc_A_t=A_t,
                    )
                    mll_cols.append(torch.logsumexp(lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1), dim=1))
                unit_mll = torch.logsumexp(torch.stack(mll_cols, dim=1), dim=1)
                return torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll))

            if self.C_classes > 1:
                spec_d = self.l1_disc[0]
                d_var = spec_d["var"]
                states, A_t = self._disc_states_list(spec_d)
                C_k = len(states)
                c_grid = torch.cat(states, dim=1)
                lp_cols = [
                    self._eval_disc_logp_for_state(spec_d, c_idx, A_t, param_env, None, self.n_units).reshape(-1)
                    for c_idx in range(C_k)
                ]
                max_len = max(col.numel() for col in lp_cols)
                log_pi = torch.stack(
                    [col.expand(max_len) if col.numel() == 1 else col for col in lp_cols], dim=1
                )
                l1_tensors = {d_var: c_grid}
                ll_mat = torch.zeros((self.n_units, C_k), dtype=torch.float64, device=self.device)
                for ov in self.outcomes:
                    pk = self.outcome_packs[ov["name"]]
                    ov_env = dict(pk["env"])
                    for pname in param_env:
                        if pname not in pk["env"]:
                            ov_env[pname] = param_env[pname]
                    y_t = ov_env[ov["name"]]
                    eta_t = eval_ast(
                        ov["eta_ast"], ov_env, context=pk["context"], plate_var=pk["plate"],
                        l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                    )
                    extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                    extra_t = {
                        ek: eval_ast(
                            east, ov_env, context=pk["context"], plate_var=pk["plate"],
                            l1_tensors=l1_tensors, n_units=self.n_units, r_max=pk["r_max"], device=self.device,
                        )
                        for ek, east in extra_dict.items()
                    }
                    ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                    ll_mat = ll_mat + ll_elem.sum(dim=2)
                unit_mll = torch.logsumexp(ll_mat + log_pi, dim=1)
                return torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll))

            unit_mll = torch.zeros(self.n_units, dtype=torch.float64, device=self.device)
            for ov in self.outcomes:
                pk = self.outcome_packs[ov["name"]]
                ov_env = dict(pk["env"])
                for pname in param_env:
                    ov_env[pname] = param_env[pname]
                y_t = ov_env[ov["name"]]
                eta_t = eval_ast(
                    ov["eta_ast"], ov_env, context="unit", plate_var=None,
                    l1_tensors=None, n_units=self.n_units, r_max=1, device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, ov_env, context="unit", plate_var=None,
                        l1_tensors=None, n_units=self.n_units, r_max=1, device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = outcome_loglik_safe(y_t, eta_t, pk["mask"], ov["dist"], ov["link"], extra_t)
                unit_mll = unit_mll + ll_elem.reshape(self.n_units)
            return unit_mll
        finally:
            for nm, yt in orig_y.items():
                self.outcome_packs[nm]["env"][nm] = yt

    def _fisher_mc_u(
        self,
        u: np.ndarray,
        h: np.ndarray,
        fisher_mc_draws: int = 32,
        seed: int = 1,
    ) -> np.ndarray:
        """Strictly PSD Expected Observed Fisher MC via Common Random Numbers + matrix-free coloring."""
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)
        M_mc = max(1, int(fisher_mc_draws))
        rng = np.random.default_rng(int(seed) + 7919)
        gen = torch.Generator(device=self.device).manual_seed(int(seed) + 7919)

        H_prior = self._prior_hessian_u(u, h)
        u_det = torch.as_tensor(u, dtype=torch.float64, device=self.device)
        h_det = torch.as_tensor(h, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            param_det, _, _ = self._unpack_env(u_det, h_det)

        use_colored = (2 * self.n_colors) < self.q_u
        H_acc = np.zeros((self.q_u, self.q_u), dtype=np.float64)

        for _ in range(M_mc):
            with torch.no_grad():
                l1_sim: Optional[Dict[str, torch.Tensor]] = None
                z_sim_init = None
                if self.d_theta > 0 and self.C_classes == 1:
                    z_sim = torch.randn((self.n_units, 1, self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
                    l1_sim = self._build_l1_cont_tensors(z_sim, param_det)
                    z_sim_init = z_sim.squeeze(1)
                elif self.d_theta > 0 and self.C_classes > 1:
                    spec_d = self.l1_disc[0]
                    d_var = spec_d["var"]
                    states, A_t = self._disc_states_list(spec_d)
                    z_sim = torch.randn((self.n_units, 1, self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
                    l1_cont = self._build_l1_cont_tensors(z_sim, param_det)
                    lp_cols = [
                        self._eval_disc_logp_for_state(spec_d, ci, A_t, param_det, l1_cont, self.n_units).reshape(-1)
                        for ci in range(len(states))
                    ]
                    log_pi = torch.stack([c.expand(self.n_units) if c.numel() == 1 else c for c in lp_cols], dim=1)
                    probs = torch.softmax(log_pi, dim=1)
                    cdf = torch.cumsum(probs, dim=1)
                    u_r = torch.rand((self.n_units, 1), generator=gen, dtype=torch.float64, device=self.device)
                    c_draw = (u_r > cdf[:, :-1]).sum(dim=1)
                    c_stack = torch.cat(states, dim=1).squeeze(0)  # [C, K or 1]
                    l1_sim = dict(l1_cont)
                    l1_sim[d_var] = c_stack[c_draw].unsqueeze(1)
                elif self.C_classes > 1:
                    spec_d = self.l1_disc[0]
                    d_var = spec_d["var"]
                    states, A_t = self._disc_states_list(spec_d)
                    lp_cols = [
                        self._eval_disc_logp_for_state(spec_d, ci, A_t, param_det, None, self.n_units).reshape(-1)
                        for ci in range(len(states))
                    ]
                    log_pi = torch.stack([c.expand(self.n_units) if c.numel() == 1 else c for c in lp_cols], dim=1)
                    probs = torch.softmax(log_pi, dim=1)
                    cdf = torch.cumsum(probs, dim=1)
                    u_r = torch.rand((self.n_units, 1), generator=gen, dtype=torch.float64, device=self.device)
                    c_draw = (u_r > cdf[:, :-1]).sum(dim=1)
                    c_stack = torch.cat(states, dim=1).squeeze(0)
                    l1_sim = {d_var: c_stack[c_draw].unsqueeze(1)}

                y_override: Dict[str, torch.Tensor] = {}
                no_l1 = (self.d_theta == 0 and self.C_classes == 1)
                for ov in self.outcomes:
                    pk = self.outcome_packs[ov["name"]]
                    ov_env = dict(pk["env"])
                    for pname in param_det:
                        if no_l1 or pname not in pk["env"]:
                            ov_env[pname] = param_det[pname]
                    ctx = "unit" if no_l1 else pk["context"]
                    pv = None if no_l1 else pk["plate"]
                    rmax = 1 if no_l1 else pk["r_max"]
                    eta_s = eval_ast(
                        ov["eta_ast"], ov_env, context=ctx, plate_var=pv,
                        l1_tensors=l1_sim, n_units=self.n_units, r_max=rmax, device=self.device,
                    )
                    extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                    extra_s = {
                        ek: eval_ast(
                            east, ov_env, context=ctx, plate_var=pv,
                            l1_tensors=l1_sim, n_units=self.n_units, r_max=rmax, device=self.device,
                        )
                        for ek, east in extra_dict.items()
                    }
                    y_s = self._simulate_outcome_y(eta_s, pk["mask"], ov["dist"], ov["link"], extra_s, rng, gen)
                    y_override[ov["name"]] = y_s.reshape(pk["env"][ov["name"]].shape)

            u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
            unit_mll = self._eval_unit_mll_vector(u_t, h_det, y_override, z_init=z_sim_init)
            if not unit_mll.requires_grad:
                continue
            w_dummy, g_u = self._prepare_double_reverse(unit_mll, u_t)
            if g_u is None:
                continue

            if use_colored:
                def mv_mc(v: torch.Tensor) -> torch.Tensor:
                    d_ll = self._double_reverse_jvp(unit_mll, u_t, v, g_u_cache=(w_dummy, g_u))
                    pb = torch.autograd.grad((d_ll.detach() * unit_mll).sum(), u_t, retain_graph=True, allow_unused=True)[0]
                    return torch.zeros_like(u_t) if pb is None else pb
                H_acc += self._assemble_colored_matvec(mv_mc)
            else:
                cols = []
                for j in range(self.q_u):
                    cj = torch.autograd.grad(g_u[j], w_dummy, retain_graph=(j + 1 < self.q_u), allow_unused=True)[0]
                    cols.append(torch.zeros_like(unit_mll) if cj is None else cj.detach())
                G = torch.stack(cols, dim=1).cpu().numpy()  # [N, q_u]
                H_acc += G.T @ G

        H_mc = H_prior + H_acc / float(M_mc)
        return 0.5 * (H_mc + H_mc.T)

    def _curvature_u(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
        curvature: str = "auto",
        louis_gamma: Optional[float] = None,
        fisher_mc_draws: int = 32,
        seed: int = 1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Dispatch Layer 2 curvature estimation: auto/hessian/ggn/louis_ggn/fisher_mc."""
        curv_req = str(curvature).lower()
        valid = ("auto", "hessian", "ggn", "louis_ggn", "fisher_mc")
        if curv_req not in valid:
            raise ValueError(f"Unknown curvature '{curvature}'. Expected one of {valid}.")
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64), {
                "curvature_requested": curv_req,
                "curvature_used": "none",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
            }

        curv_eff = "hessian" if curv_req == "auto" else curv_req
        if curv_eff == "hessian":
            H = self._hessian_u(u, h, z_cache)
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "hessian",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
            }

        if curv_eff == "ggn":
            H = self._ggn_or_louis_u(u, h, z_cache=z_cache, use_louis=False, louis_gamma=0.0)
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "ggn",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
            }

        if curv_eff == "louis_ggn":
            gamma = 1.0 if louis_gamma is None else float(louis_gamma)
            H = self._ggn_or_louis_u(u, h, z_cache=z_cache, use_louis=True, louis_gamma=gamma)
            min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (H + H.T))))
            if min_eig <= 1e-8:
                if louis_gamma is None:
                    H_fb = self._fisher_mc_u(u, h, fisher_mc_draws=fisher_mc_draws, seed=seed)
                    return H_fb, {
                        "curvature_requested": curv_req,
                        "curvature_used": "fisher_mc",
                        "damping_added": 0.0,
                        "fallback_to_fisher_mc": True,
                        "louis_gamma": gamma,
                        "fisher_mc_draws": int(fisher_mc_draws),
                    }
                damp = float(max(1e-6 - min_eig, 0.0))
                H = H + damp * np.eye(self.q_u, dtype=np.float64)
                return H, {
                    "curvature_requested": curv_req,
                    "curvature_used": "louis_ggn",
                    "damping_added": damp,
                    "fallback_to_fisher_mc": False,
                    "louis_gamma": gamma,
                }
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "louis_ggn",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
                "louis_gamma": gamma,
            }

        H_mc = self._fisher_mc_u(u, h, fisher_mc_draws=fisher_mc_draws, seed=seed)
        return H_mc, {
            "curvature_requested": curv_req,
            "curvature_used": "fisher_mc",
            "damping_added": 0.0,
            "fallback_to_fisher_mc": False,
            "fisher_mc_draws": int(fisher_mc_draws),
        }

    def _try_eval_scalar(self, ast_node: Dict[str, Any]) -> Optional[float]:
        """Safely evaluate a constant/data AST node (handles negative constants `neg(const)`!)."""
        try:
            with torch.no_grad():
                v = eval_ast(ast_node, self.raw_tensors, context="param", device=self.device)
                if v.numel() == 1:
                    val = float(v.item())
                    return val if math.isfinite(val) else None
        except Exception:
            return None
        return None

    def _smart_init(self) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic well-conditioned unconstrained starting values (with class & factor symmetry breaking)."""
        u0 = np.zeros(self.q_u, dtype=np.float64)
        for blk, a, b, shp in self.u_slices:
            d = b - a
            if d == 0:
                continue
            ord_ax = blk.get("ordered_axis")
            if ord_ax is not None:
                arr = np.full(shp, -0.2, dtype=np.float64)
                arr_t = np.moveaxis(arr, int(ord_ax) - 1, -1)
                arr_t[..., 0] = -0.8
                u0[a:b] = np.moveaxis(arr_t, -1, int(ord_ax) - 1).ravel(order="F")
            elif self.C_classes > 1 and len(shp) == 2 and (shp[1] == self.C_classes or shp[0] == self.C_classes) and blk.get("fix_vals") is None:
                if shp[1] == self.C_classes:
                    spread = np.linspace(-0.75, 0.75, shp[1])[None, :] + np.linspace(-0.15, 0.15, shp[0])[:, None]
                else:
                    spread = np.linspace(-0.75, 0.75, shp[0])[:, None] + np.linspace(-0.15, 0.15, shp[1])[None, :]
                u0[a:b] = spread.ravel(order="F")
            elif self.C_classes > 1 and len(shp) == 1 and shp[0] == self.C_classes and blk["bijector"] == "identity" and blk.get("fix_vals") is None:
                base_m = self._try_eval_scalar(blk["arg_asts"][0]) if (blk["dist"] == "normal" and len(blk["arg_asts"]) >= 1) else 0.0
                u0[a:b] = (base_m or 0.0) + np.linspace(-0.6, 0.6, self.C_classes)
            elif blk["bijector"] in ("logit", "unit_interval"):
                a_p = self._try_eval_scalar(blk["arg_asts"][0]) if len(blk["arg_asts"]) >= 1 else None
                b_p = self._try_eval_scalar(blk["arg_asts"][1]) if len(blk["arg_asts"]) >= 2 else None
                if a_p is not None and b_p is not None and (a_p + b_p) > 0:
                    m_p = float(np.clip(a_p / max(a_p + b_p, 1e-6), 0.05, 0.95))
                    u0[a:b] = math.log(m_p / (1.0 - m_p))
                else:
                    u0[a:b] = -1.2
            elif blk["dist"] == "normal" and len(blk["arg_asts"]) >= 1:
                mu_p = self._try_eval_scalar(blk["arg_asts"][0])
                if mu_p is not None:
                    if len(shp) >= 2 and abs(mu_p) < 1e-8 and self.d_theta >= 2:
                        u0[a:b] = 0.5 + 0.1 * np.sin(np.arange(1, d + 1, dtype=np.float64))
                    else:
                        u0[a:b] = mu_p

        h0 = np.zeros(self.dim_h, dtype=np.float64)
        for blk, a, b, shp in self.h_slices:
            d = b - a
            if d == 0:
                continue
            if blk["bijector"] in ("log", "positive"):
                h0[a:b] = -0.3
            elif blk["bijector"] == "cov":
                h0[a:b] = 0.0
        return u0, h0

    def fit(self, method: str = "cvb", **kwargs: Any) -> FitResult:
        if method not in SOLVER_REGISTRY:
            raise ValueError(
                f"Unknown solver '{method}'. Registered solvers: {sorted(SOLVER_REGISTRY)}."
            )
        return SOLVER_REGISTRY[method](self, **kwargs)


@register_solver("cvb")
def solve_cvb(
    eng: GLLVAMPyTorchEngine,
    outer_method: str = "auto",
    outer_gh: int = 5,
    S_draws: int = 1000,
    M_psis: int = 800,
    k_stop: float = 0.7,
    seed: int = 1,
    curvature: str = "auto",
    louis_gamma: Optional[float] = None,
    fisher_mc_draws: int = 32,
    **_: Any,
) -> FitResult:
    """3-Layer Collapsed Variational / Quadrature-Laplace Bayes solver."""
    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    u_init, h_init = eng._smart_init()
    z_zero = (
        [torch.zeros((eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device) for _ in range(eng.C_classes)]
        if (eng.d_theta > 0 and eng.C_classes > 1)
        else (torch.zeros((eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device) if eng.d_theta > 0 else None)
    )
    z_anchor = [z_zero]
    last_curv_meta: List[Dict[str, Any]] = [{
        "curvature_requested": str(curvature).lower(),
        "curvature_used": "hessian" if str(curvature).lower() == "auto" else str(curvature).lower(),
        "damping_added": 0.0,
        "fallback_to_fisher_mc": False,
    }]

    def solve_layer2(
        h_vec: np.ndarray,
        u_start: np.ndarray,
        gtol: float = 1e-6,
        maxiter: int = 200,
        curv_override: Optional[str] = None,
    ):
        if eng.q_u == 0:
            val, _, _, z_out = eng.eval_neg_log_post(np.zeros(0), h_vec, z_cache=z_anchor[0], need_grad=False)
            z_anchor[0] = z_out
            return -val, np.zeros(0), np.zeros((0, 0)), np.zeros(0, dtype=np.int64), z_out, True

        z_cur = [z_anchor[0]]

        def obj_u(u_vec: np.ndarray):
            val, gu, _, z_new = eng.eval_neg_log_post(u_vec, h_vec, z_cache=z_cur[0], need_grad=True)
            z_cur[0] = z_new
            return val, gu

        r_u = optimize.minimize(
            obj_u, u_start.copy(), method="L-BFGS-B", jac=True,
            options={"ftol": 1e-10, "gtol": gtol, "maxiter": maxiter},
        )
        u_star = r_u.x
        z_anchor[0] = z_cur[0]
        curv_use = curvature if curv_override is None else curv_override
        H_u, c_meta = eng._curvature_u(
            u_star, h_vec, z_cache=z_cur[0],
            curvature=curv_use, louis_gamma=louis_gamma,
            fisher_mc_draws=fisher_mc_draws, seed=seed,
        )
        if curv_override is None:
            last_curv_meta[0] = c_meta
        L_perm, perm, logdet_H = rcm_cholesky(H_u)
        log_post_h = -float(r_u.fun) + 0.5 * eng.q_u * _LOG_2PI - 0.5 * logdet_H
        ok_u = bool(r_u.success or r_u.status == 0)
        return log_post_h, u_star, L_perm, perm, z_cur[0], ok_u

    if eng.dim_h == 0:
        h0 = np.zeros(0, dtype=np.float64)
        log_ev, u_hat, L_perm, perm, z_hat, ok_u = solve_layer2(h0, u_init, gtol=1e-6, maxiter=250)
        draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        draws_nat = eng._to_natural_batch(draws_u, draws_h)
        est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
        vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])
        unit_mean, unit_sd = eng._compute_unit_scores(u_hat, h0, z_hat)
        return FitResult(
            par_names=eng.par_names,
            estimate=est,
            sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
            vcov=vc,
            draws=draws_nat,
            log_evidence=float(log_ev),
            converged=ok_u,
            unit_mean=unit_mean,
            unit_sd=unit_sd,
            diagnostics={
                "method": "cvb",
                "device": str(eng.device),
                "seed": int(seed),
                "compile_sec": eng.compile_sec,
                "fit_sec": time.perf_counter() - t0,
                "q_u": eng.q_u,
                "dim_h": 0,
                "n_colors": eng.n_colors,
                "outer_method": "laplace",
                "pareto_k_h": None,
                **last_curv_meta[0],
            },
        )

    u_mode_anchor = [u_init.copy()]
    inner_failures = [0]
    inner_maxit = max(120, 2 * eng.q_u)
    # Discrete-outcome Fisher MC is piecewise-constant in h; use smooth louis_ggn
    # only to locate the outer proposal center (h_hat, H_h), then evaluate all
    # outer quadrature/PSIS nodes with the exact requested curvature.
    outer_prop_curv = "louis_ggn" if str(curvature).lower() == "fisher_mc" else None

    def neg_marginal_h_opt(h_vec: np.ndarray) -> float:
        lp, u_s, _, _, _, _ = solve_layer2(
            h_vec, u_mode_anchor[0], gtol=1e-4, maxiter=inner_maxit, curv_override=outer_prop_curv
        )
        if np.all(np.isfinite(u_s)):
            u_mode_anchor[0] = u_s
        return -lp

    res_h = optimize.minimize(
        neg_marginal_h_opt, h_init, method="BFGS",
        options={"gtol": 2e-3, "eps": 2e-3, "maxiter": 25},
    )
    h_hat = res_h.x
    lp0, u_hat_mode, _, _, z_hat_mode, ok_mode = solve_layer2(
        h_hat, u_mode_anchor[0], gtol=1e-6, maxiter=max(180, 3 * eng.q_u), curv_override=outer_prop_curv
    )
    f0 = -lp0

    def neg_marginal_h_fixed(h_vec: np.ndarray) -> float:
        lp, _, _, _, _, _ = solve_layer2(
            h_vec, u_hat_mode, gtol=1e-5, maxiter=inner_maxit, curv_override=outer_prop_curv
        )
        return -lp

    H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
    eps_h = 3e-3
    for i in range(eng.dim_h):
        ei = np.zeros(eng.dim_h)
        ei[i] = eps_h
        fp = neg_marginal_h_fixed(h_hat + ei)
        fm = neg_marginal_h_fixed(h_hat - ei)
        H_h[i, i] = max((fp - 2.0 * f0 + fm) / (eps_h**2), 0.25)
        for j in range(i + 1, eng.dim_h):
            ej = np.zeros(eng.dim_h)
            ej[j] = eps_h
            fpp = neg_marginal_h_fixed(h_hat + ei + ej)
            fpm = neg_marginal_h_fixed(h_hat + ei - ej)
            fmp = neg_marginal_h_fixed(h_hat - ei + ej)
            fmm = neg_marginal_h_fixed(h_hat - ei - ej)
            H_h[i, j] = H_h[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps_h**2)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H_h + H_h.T))
    H_h_pd = eigvecs @ np.diag(np.maximum(eigvals, 0.25)) @ eigvecs.T
    V_h = np.linalg.inv(H_h_pd)
    S_h = linalg.cholesky(0.5 * (V_h + V_h.T), lower=True)
    log_det_S = float(np.sum(np.log(np.diag(S_h))))

    use_method = outer_method if outer_method != "auto" else ("aghq" if eng.dim_h <= 3 else "psis")
    pareto_k = None
    if use_method == "aghq":
        n_pt = outer_gh if eng.dim_h <= 2 else min(outer_gh, 3)
        Z_h, lw_h = gh_grid_nd(eng.dim_h, n_pt)
        H_nodes = h_hat[None, :] + Z_h @ S_h.T
        M = H_nodes.shape[0]
        log_posts = np.zeros(M)
        u_stars = np.zeros((M, eng.q_u))
        L_perm_list, perm_list = [], []
        for m in range(M):
            lp_m, u_m, L_m, p_m, _, ok_m = solve_layer2(H_nodes[m], u_hat_mode, gtol=1e-6, maxiter=120)
            if not ok_m:
                inner_failures[0] += 1
            log_posts[m] = lp_m
            u_stars[m] = u_m
            L_perm_list.append(L_m)
            perm_list.append(p_m)
        log_phi_h = -0.5 * np.sum(Z_h**2, axis=1) - 0.5 * eng.dim_h * _LOG_2PI
        log_unnorm = log_posts + log_det_S + lw_h - log_phi_h
        mx = float(np.max(log_unnorm))
        log_ev = mx + float(np.log(np.sum(np.exp(log_unnorm - mx))))
        weights = np.exp(log_unnorm - log_ev)
    else:
        df_t = 6.0
        scale_mult = np.ones(eng.dim_h, dtype=np.float64)
        for k_ax in range(eng.dim_h):
            e_ax = np.zeros(eng.dim_h)
            e_ax[k_ax] = 2.5
            lp_p, _, _, _, _, _ = solve_layer2(h_hat + S_h @ e_ax, u_hat_mode, gtol=1e-6, maxiter=100)
            lp_m, _, _, _, _, _ = solve_layer2(h_hat - S_h @ e_ax, u_hat_mode, gtol=1e-6, maxiter=100)
            if max(lp_p - lp0, lp_m - lp0) > -2.0:
                scale_mult[k_ax] = 1.25
        S_prop = S_h * scale_mult[None, :]
        log_det_Sprop = float(np.sum(np.log(np.diag(S_prop))))

        half_M = max(32, int(M_psis) // 2)
        M_norm = half_M // 2
        M_t = half_M - M_norm
        w_mix_norm = float(M_norm) / float(half_M)
        w_mix_t = float(M_t) / float(half_M)
        z_norm_half = rng.standard_normal((M_norm, eng.dim_h))
        z_t_raw = rng.standard_normal((M_t, eng.dim_h))
        chi_t = rng.chisquare(df_t, size=(M_t, 1))
        z_t_half = z_t_raw / np.sqrt(chi_t / df_t)
        Z_half = np.vstack([z_norm_half, z_t_half])
        Z_all = np.vstack([Z_half, -Z_half])
        M = Z_all.shape[0]

        r2 = np.sum(Z_all**2, axis=1)
        lp_n = -0.5 * r2 - 0.5 * eng.dim_h * _LOG_2PI
        lp_t = (
            math.lgamma(0.5 * (df_t + eng.dim_h)) - math.lgamma(0.5 * df_t)
            - 0.5 * eng.dim_h * math.log(df_t * math.pi)
            - 0.5 * (df_t + eng.dim_h) * np.log1p(r2 / df_t)
        )
        log_q_h = np.logaddexp(math.log(w_mix_norm) + lp_n, math.log(w_mix_t) + lp_t) - log_det_Sprop

        H_nodes = h_hat[None, :] + Z_all @ S_prop.T
        log_posts = np.zeros(M)
        u_stars = np.zeros((M, eng.q_u))
        L_perm_list, perm_list = [], []
        for m in range(M):
            lp_m, u_m, L_m, p_m, _, ok_m = solve_layer2(H_nodes[m], u_hat_mode, gtol=1e-6, maxiter=100)
            if not ok_m:
                inner_failures[0] += 1
            log_posts[m] = lp_m
            u_stars[m] = u_m
            L_perm_list.append(L_m)
            perm_list.append(p_m)
        log_ratios = log_posts - log_q_h
        weights, pareto_k, log_ev = psis_smooth_log_weights(log_ratios)
        if pareto_k is not None and pareto_k > float(k_stop):
            raise RuntimeError(
                f"PSIS Pareto k_hat = {pareto_k:.3f} exceeds hard stop k_stop = {k_stop:.2f}. "
                "Fallback: run fit(g, jaba::gibbs())."
            )

    idx_s = rng.choice(M, size=S_draws, replace=True, p=weights)
    draws_h = H_nodes[idx_s]
    draws_u = np.zeros((S_draws, eng.q_u), dtype=np.float64)
    for m in np.unique(idx_s):
        rows = np.where(idx_s == m)[0]
        draws_u[rows] = sample_from_rcm_cholesky(L_perm_list[m], perm_list[m], u_stars[m], len(rows), rng)

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0)
    vc = np.cov(draws_nat, rowvar=False)
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    unit_mean, unit_sd = eng._compute_unit_scores(u_hat_mode, h_hat, z_hat_mode)
    g_norm_h = float(np.max(np.abs(res_h.jac))) if hasattr(res_h, "jac") and res_h.jac is not None else 0.0
    outer_ok = bool((res_h.success or g_norm_h < 1e-1) and ok_mode and np.isfinite(log_ev))
    return FitResult(
        par_names=eng.par_names,
        estimate=est,
        sd=np.sqrt(np.maximum(np.diag(vc), 0.0)),
        vcov=vc,
        draws=draws_nat,
        log_evidence=float(log_ev),
        converged=outer_ok,
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics={
            "method": "cvb",
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": eng.n_colors,
            "outer_method": use_method,
            "outer_nodes": int(M),
            "pareto_k_h": pareto_k,
            "inner_failures": int(inner_failures[0]),
            **last_curv_meta[0],
        },
    )


def _solve_vi_core(
    eng: GLLVAMPyTorchEngine,
    method: str = "iwvi",
    K: int = 16,
    rule: str = "mc",
    batch: int = 500,
    steps: int = 600,
    lr: float = 0.04,
    S_draws: int = 1000,
    seed: int = 1,
    points: Optional[int] = None,
    optimizer: Optional[str] = None,
    **_: Any,
) -> FitResult:
    if eng.d_theta <= 0:
        raise ValueError(f"{method}() requires continuous Layer 1 latents (d_theta > 0); use cvb().")
    if eng.C_classes > 1:
        raise ValueError(f"{method}() does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use cvb().")

    rule_norm = str(rule or "mc").lower()
    if method == "gvaq":
        rule_norm = "gh"
        K = 1
    if rule_norm not in ("mc", "gh"):
        raise ValueError(f"Unsupported VI integration rule '{rule}' (use 'mc' or 'gh').")

    is_gh = (rule_norm == "gh")
    is_iw_method = (method == "iwvi")
    K_mc = max(1, int(K))
    use_iw_bound = is_iw_method and (K_mc > 1)
    if is_gh and eng.d_theta > 3:
        raise ValueError(
            f"{method}(rule='gh') deterministic Gauss-Hermite VI requires d_theta <= 3 (got {eng.d_theta}); use iwvi(rule='mc')."
        )

    t0 = time.perf_counter()
    S_draws = max(2, int(S_draws))
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))

    u_init, h_init = eng._smart_init()
    u_param = torch.tensor(u_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.q_u > 0))
    h_param = torch.tensor(h_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.dim_h > 0))
    mu_z = torch.zeros((eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device, requires_grad=True)
    log_sd_z = torch.full((eng.n_units, eng.d_theta), -0.3, dtype=torch.float64, device=eng.device, requires_grad=True)

    obs_units = torch.nonzero(eng.has_obs_unit, as_tuple=False).squeeze(-1)
    n_active = int(obs_units.numel())
    use_mb = (not is_gh) and is_iw_method and (int(batch) > 0) and (int(batch) < n_active)

    # Precompute deterministic Gauss-Hermite nodes, weights, and standard normal log-density for rule='gh'
    Z_gh_t: Optional[torch.Tensor] = None
    w_gh_t: Optional[torch.Tensor] = None
    lw_gh_t: Optional[torch.Tensor] = None
    log_phi_gh_t: Optional[torch.Tensor] = None
    if is_gh:
        n_gh_q = int(points) if points is not None else int(eng.n_gh)
        Z_np, lw_np = gh_grid_nd(eng.d_theta, n_gh_q)
        Z_gh_t = torch.as_tensor(Z_np, dtype=torch.float64, device=eng.device)
        lw_raw = torch.as_tensor(lw_np, dtype=torch.float64, device=eng.device)
        lw_gh_t = lw_raw - torch.logsumexp(lw_raw, dim=0)
        w_gh_t = torch.exp(lw_gh_t)
        log_phi_gh_t = -0.5 * (Z_gh_t ** 2).sum(dim=1) - 0.5 * eng.d_theta * _LOG_2PI

    opt_raw = None if optimizer in (None, "auto") else str(optimizer).lower()
    opt_kind = opt_raw or ("lbfgs" if is_gh else "adam")
    if opt_kind not in ("lbfgs", "adam"):
        raise ValueError(f"Unsupported optimizer '{optimizer}' (use 'auto', 'lbfgs', or 'adam').")

    def _gh_unit_obj(lj: torch.Tensor, lsd_b: torch.Tensor) -> torch.Tensor:
        assert w_gh_t is not None and lw_gh_t is not None and log_phi_gh_t is not None
        if use_iw_bound:
            # Deterministic importance-weighted GH (Variational AGHQ):
            # log sum_q w_q * p(y_i, mu_i + s_i z_q | u) / q_i(mu_i + s_i z_q)
            log_q = log_phi_gh_t.unsqueeze(0) - lsd_b.sum(dim=1, keepdim=True)
            return torch.logsumexp(lw_gh_t.unsqueeze(0) + lj - log_q, dim=1)
        ent_i = 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_b.sum(dim=1)
        return (lj * w_gh_t.unsqueeze(0)).sum(dim=1) + ent_i

    recent_elbo: List[float] = []
    lbfgs_conv: Optional[bool] = None
    n_iters_done = 0

    if is_gh and opt_kind == "lbfgs":
        n_mu = eng.n_units * eng.d_theta
        x0 = np.concatenate([
            u_init.astype(np.float64),
            h_init.astype(np.float64),
            np.zeros(n_mu, dtype=np.float64),
            np.full(n_mu, -0.3, dtype=np.float64),
        ])
        bounds = (
            [(None, None)] * (eng.q_u + eng.dim_h + n_mu)
            + [(-5.0, 2.5)] * n_mu
        )
        assert Z_gh_t is not None

        def _gh_neg_elbo_and_grad(x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
            xt = torch.tensor(x_vec, dtype=torch.float64, device=eng.device, requires_grad=True)
            off = 0
            ut = xt[off : off + eng.q_u]
            off += eng.q_u
            ht = xt[off : off + eng.dim_h]
            off += eng.dim_h
            mt = xt[off : off + n_mu].view(eng.n_units, eng.d_theta)
            off += n_mu
            lsdt = xt[off : off + n_mu].view(eng.n_units, eng.d_theta)
            sdt = torch.exp(lsdt)

            param_env, lp_u, lp_h = eng._unpack_env(ut, ht)
            z_s = mt.unsqueeze(1) + sdt.unsqueeze(1) * Z_gh_t.unsqueeze(0)
            lj = eng._unit_log_joint_cont(z_s, param_env)
            u_val = _gh_unit_obj(lj, lsdt)
            elbo = torch.where(eng.has_obs_unit, u_val, torch.zeros_like(u_val)).sum() + lp_u + lp_h
            neg_elbo = -elbo
            if not bool(torch.isfinite(neg_elbo).item()):
                return 1e30, np.zeros_like(x_vec)
            g = torch.autograd.grad(neg_elbo, xt, allow_unused=True)[0]
            g_np = np.zeros_like(x_vec) if g is None else g.detach().cpu().numpy().astype(np.float64, copy=False)
            if not np.all(np.isfinite(g_np)):
                return 1e30, np.zeros_like(x_vec)
            return float(neg_elbo.item()), g_np

        res_opt = optimize.minimize(
            _gh_neg_elbo_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max(50, int(steps)), "ftol": 1e-10, "gtol": 1e-5},
        )
        x_hat = res_opt.x
        off = 0
        u_hat = x_hat[off : off + eng.q_u].copy()
        off += eng.q_u
        h_hat = x_hat[off : off + eng.dim_h].copy()
        off += eng.dim_h
        mu_det = torch.tensor(x_hat[off : off + n_mu].reshape(eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device)
        off += n_mu
        lsd_det = torch.tensor(np.clip(x_hat[off : off + n_mu].reshape(eng.n_units, eng.d_theta), -5.0, 2.5), dtype=torch.float64, device=eng.device)
        sd_det = torch.exp(lsd_det)
        u_param = torch.tensor(u_hat, dtype=torch.float64, device=eng.device)
        h_param = torch.tensor(h_hat, dtype=torch.float64, device=eng.device)
        final_elbo = float(-res_opt.fun)
        lbfgs_conv = bool(res_opt.success or (np.isfinite(final_elbo) and np.max(np.abs(res_opt.jac)) < 1e-2))
        n_iters_done = int(getattr(res_opt, "nit", 0))
    else:
        opt_params = [mu_z, log_sd_z] + ([u_param] if eng.q_u > 0 else []) + ([h_param] if eng.dim_h > 0 else [])
        opt = torch.optim.Adam(opt_params, lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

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

            mu_b = mu_z[b_idx] if b_idx is not None else mu_z
            lsd_b = torch.clamp(log_sd_z[b_idx] if b_idx is not None else log_sd_z, -5.0, 2.5)
            sd_b = torch.exp(lsd_b)

            if is_gh:
                assert Z_gh_t is not None
                z_s = mu_b.unsqueeze(1) + sd_b.unsqueeze(1) * Z_gh_t.unsqueeze(0)
                lj = eng._unit_log_joint_cont(z_s, param_env, unit_idx=b_idx)
                unit_obj = _gh_unit_obj(lj, lsd_b).sum() * scale_n
            else:
                eps = torch.randn((mu_b.shape[0], K_mc, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
                z_s = mu_b.unsqueeze(1) + sd_b.unsqueeze(1) * eps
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
        n_iters_done = int(steps)

        u_hat = u_param.detach().cpu().numpy()
        h_hat = h_param.detach().cpu().numpy()
        mu_det = mu_z.detach()
        lsd_det = torch.clamp(log_sd_z.detach(), -5.0, 2.5)
        sd_det = torch.exp(lsd_det)
        with torch.no_grad():
            p_env, lp_u_f, lp_h_f = eng._unpack_env(u_param.detach(), h_param.detach())
            if is_gh:
                assert Z_gh_t is not None
                z_f = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * Z_gh_t.unsqueeze(0)
                lj_f = eng._unit_log_joint_cont(z_f, p_env)
                u_val = _gh_unit_obj(lj_f, lsd_det)
            else:
                K_eval = 1 if (is_iw_method and K_mc == 1) else max(16, K_mc)
                eps_f = torch.randn((eng.n_units, K_eval, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
                z_f = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_f
                lj_f = eng._unit_log_joint_cont(z_f, p_env)
                if use_iw_bound:
                    lq_f = -0.5 * (eps_f**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
                    u_val = torch.logsumexp(lj_f - lq_f, dim=1) - math.log(float(eps_f.shape[1]))
                else:
                    u_val = lj_f.mean(dim=1) + 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_det.sum(dim=1)
            final_elbo = float(torch.where(eng.has_obs_unit, u_val, torch.zeros_like(u_val)).sum().item() + lp_u_f.item() + lp_h_f.item())

    if is_gh:
        assert Z_gh_t is not None
        z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * Z_gh_t.unsqueeze(0)
        lq_h_fixed = None
    else:
        K_hess = max(16, K_mc)
        eps_h = torch.randn((eng.n_units, K_hess, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
        z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_h
        lq_h_fixed = -0.5 * (eps_h**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI

    def _unit_vi_obj(lj_e: torch.Tensor) -> torch.Tensor:
        if is_gh:
            return _gh_unit_obj(lj_e, lsd_det)
        if use_iw_bound:
            assert lq_h_fixed is not None
            return torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(z_h_fixed.shape[1]))
        return lj_e.mean(dim=1)

    if eng.q_u > 0:
        h_det_t = h_param.detach()

        def grad_u_vi(u_vec: np.ndarray) -> np.ndarray:
            ut = torch.as_tensor(u_vec, dtype=torch.float64, device=eng.device).clone().requires_grad_(True)
            p_e, lp_u_e, lp_h_e = eng._unpack_env(ut, h_det_t)
            lj_e = eng._unit_log_joint_cont(z_h_fixed, p_e)
            u_e = _unit_vi_obj(lj_e)
            obj_e = torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e
            g = torch.autograd.grad(-obj_e, ut, allow_unused=True)[0]
            return np.zeros(eng.q_u) if g is None else g.detach().cpu().numpy()

        H_u = eval_colored_hessian(grad_u_vi, u_hat, eng.hess_rows, eng.hess_cols, eng.color_groups)
        L_perm, perm, _ = rcm_cholesky(H_u)
        draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
    else:
        draws_u = np.zeros((S_draws, 0), dtype=np.float64)

    if eng.dim_h > 0:
        u_det_t = u_param.detach()

        def grad_h_vi(h_vec: np.ndarray) -> np.ndarray:
            ht = torch.as_tensor(h_vec, dtype=torch.float64, device=eng.device).clone().requires_grad_(True)
            p_e, lp_u_e, lp_h_e = eng._unpack_env(u_det_t, ht)
            lj_e = eng._unit_log_joint_cont(z_h_fixed, p_e)
            u_e = _unit_vi_obj(lj_e)
            obj_e = torch.where(eng.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e + lp_h_e
            g = torch.autograd.grad(-obj_e, ht, allow_unused=True)[0]
            return np.zeros(eng.dim_h) if g is None else g.detach().cpu().numpy()

        g0_h = grad_h_vi(h_hat)
        H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
        eps_fd = 1e-4
        for i in range(eng.dim_h):
            dh = np.zeros(eng.dim_h, dtype=np.float64)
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

    with torch.no_grad():
        p_env, _, _ = eng._unpack_env(u_param.detach(), h_param.detach())
        l1_mu = eng._build_l1_cont_tensors(mu_det.unsqueeze(1), p_env)
        l1_hi = eng._build_l1_cont_tensors((mu_det + sd_det).unsqueeze(1), p_env)
        means, sds = [], []
        for spec_c in eng.l1_cont:
            mv = l1_mu[spec_c["var"]][:, 0, :]
            sv = torch.abs(l1_hi[spec_c["var"]][:, 0, :] - mv)
            for cc in range(mv.shape[1]):
                means.append(mv[:, cc].cpu().numpy())
                sds.append(sv[:, cc].cpu().numpy())
        unit_mean = np.column_stack(means)
        unit_sd = np.column_stack(sds)

    if lbfgs_conv is not None:
        conv_ok = lbfgs_conv
    else:
        w_len = min(40, len(recent_elbo) // 4)
        conv_ok = bool(np.isfinite(final_elbo))
        if w_len >= 5 and conv_ok:
            prev_m = float(np.mean(recent_elbo[-2 * w_len : -w_len]))
            curr_m = float(np.mean(recent_elbo[-w_len:]))
            rel_chg = abs(curr_m - prev_m) / max(abs(curr_m), 1.0)
            conv_ok = bool(np.isfinite(rel_chg) and rel_chg < 0.05)

    if is_gh:
        obj_label = "iwvi_gh" if use_iw_bound else "gvaq"
    else:
        obj_label = "iwvi" if use_iw_bound else "elbo"

    return FitResult(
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
            "rule": rule_norm,
            "objective": obj_label,
            "optimizer": opt_kind,
            "K": int(K_mc),
            "points": (int(points) if points is not None else int(eng.n_gh)) if is_gh else None,
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": eng.n_colors,
            "outer_method": method,
            "pareto_k_h": None,
            "steps": n_iters_done,
        },
    )


@register_solver("iwvi")
def solve_iwvi(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="iwvi", **kwargs)


@register_solver("gvaq")
def solve_gvaq(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    kwargs = dict(kwargs)
    kwargs["rule"] = "gh"
    kwargs["K"] = 1
    return _solve_vi_core(eng, method="gvaq", **kwargs)


@register_solver("gva")
def solve_gva(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="gva", **kwargs)
