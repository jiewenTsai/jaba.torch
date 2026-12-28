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
                raise RuntimeError(f"cvb() quadrature Layer 1 requires d_theta <= 3 (got {self.d_theta}); use gva() or iwvi().")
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

    def solve_layer2(h_vec: np.ndarray, u_start: np.ndarray, gtol: float = 1e-6, maxiter: int = 200):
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
        H_u = eng._hessian_u(u_star, h_vec, z_cur[0])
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
            },
        )

    u_mode_anchor = [u_init.copy()]
    inner_failures = [0]
    inner_maxit = max(120, 2 * eng.q_u)

    def neg_marginal_h_opt(h_vec: np.ndarray) -> float:
        lp, u_s, _, _, _, _ = solve_layer2(h_vec, u_mode_anchor[0], gtol=1e-4, maxiter=inner_maxit)
        if np.all(np.isfinite(u_s)):
            u_mode_anchor[0] = u_s
        return -lp

    res_h = optimize.minimize(
        neg_marginal_h_opt, h_init, method="BFGS",
        options={"gtol": 2e-3, "eps": 2e-3, "maxiter": 25},
    )
    h_hat = res_h.x
    lp0, u_hat_mode, _, _, z_hat_mode, ok_mode = solve_layer2(h_hat, u_mode_anchor[0], gtol=1e-6, maxiter=max(180, 3 * eng.q_u))
    f0 = -lp0

    def neg_marginal_h_fixed(h_vec: np.ndarray) -> float:
        lp, _, _, _, _, _ = solve_layer2(h_vec, u_hat_mode, gtol=1e-5, maxiter=inner_maxit)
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
        },
    )


def _solve_vi_core(
    eng: GLLVAMPyTorchEngine,
    method: str = "gva",
    K: int = 16,
    batch: int = 500,
    steps: int = 600,
    lr: float = 0.04,
    S_draws: int = 1000,
    seed: int = 1,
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

    u_init, h_init = eng._smart_init()
    u_param = torch.tensor(u_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.q_u > 0))
    h_param = torch.tensor(h_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.dim_h > 0))
    mu_z = torch.zeros((eng.n_units, eng.d_theta), dtype=torch.float64, device=eng.device, requires_grad=True)
    log_sd_z = torch.full((eng.n_units, eng.d_theta), -0.3, dtype=torch.float64, device=eng.device, requires_grad=True)

    opt_params = [mu_z, log_sd_z] + ([u_param] if eng.q_u > 0 else []) + ([h_param] if eng.dim_h > 0 else [])
    opt = torch.optim.Adam(opt_params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

    obs_units = torch.nonzero(eng.has_obs_unit, as_tuple=False).squeeze(-1)
    n_active = int(obs_units.numel())
    use_mb = (method == "iwvi") and (int(batch) > 0) and (int(batch) < n_active)
    K_mc = max(2, int(K))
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

        mu_b = mu_z[b_idx] if b_idx is not None else mu_z
        lsd_b = torch.clamp(log_sd_z[b_idx] if b_idx is not None else log_sd_z, -5.0, 2.5)
        sd_b = torch.exp(lsd_b)

        eps = torch.randn((mu_b.shape[0], K_mc, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
        z_s = mu_b.unsqueeze(1) + sd_b.unsqueeze(1) * eps
        lj = eng._unit_log_joint_cont(z_s, param_env, unit_idx=b_idx)
        if method == "iwvi":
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

    u_hat = u_param.detach().cpu().numpy()
    h_hat = h_param.detach().cpu().numpy()
    mu_det = mu_z.detach()
    lsd_det = torch.clamp(log_sd_z.detach(), -5.0, 2.5)
    sd_det = torch.exp(lsd_det)
    with torch.no_grad():
        p_env, lp_u_f, lp_h_f = eng._unpack_env(u_param.detach(), h_param.detach())
        eps_f = torch.randn((eng.n_units, max(16, K_mc), eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
        z_f = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_f
        lj_f = eng._unit_log_joint_cont(z_f, p_env)
        if method == "iwvi":
            lq_f = -0.5 * (eps_f**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI
            u_val = torch.logsumexp(lj_f - lq_f, dim=1) - math.log(float(eps_f.shape[1]))
        else:
            u_val = lj_f.mean(dim=1) + 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + lsd_det.sum(dim=1)
        final_elbo = float(torch.where(eng.has_obs_unit, u_val, torch.zeros_like(u_val)).sum().item() + lp_u_f.item() + lp_h_f.item())

    eps_h = torch.randn((eng.n_units, max(16, K_mc), eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)
    z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_h
    lq_h_fixed = -0.5 * (eps_h**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * eng.d_theta * _LOG_2PI

    if eng.q_u > 0:
        h_det_t = h_param.detach()

        def grad_u_vi(u_vec: np.ndarray) -> np.ndarray:
            ut = torch.as_tensor(u_vec, dtype=torch.float64, device=eng.device).clone().requires_grad_(True)
            p_e, lp_u_e, lp_h_e = eng._unpack_env(ut, h_det_t)
            lj_e = eng._unit_log_joint_cont(z_h_fixed, p_e)
            u_e = (torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(eps_h.shape[1]))) if method == "iwvi" else lj_e.mean(dim=1)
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
            u_e = (torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(eps_h.shape[1]))) if method == "iwvi" else lj_e.mean(dim=1)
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

    w_len = min(40, len(recent_elbo) // 4)
    conv_ok = bool(np.isfinite(final_elbo))
    if w_len >= 5 and conv_ok:
        prev_m = float(np.mean(recent_elbo[-2 * w_len : -w_len]))
        curr_m = float(np.mean(recent_elbo[-w_len:]))
        rel_chg = abs(curr_m - prev_m) / max(abs(curr_m), 1.0)
        conv_ok = bool(np.isfinite(rel_chg) and rel_chg < 0.05)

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
            "device": str(eng.device),
            "seed": int(seed),
            "compile_sec": eng.compile_sec,
            "fit_sec": time.perf_counter() - t0,
            "q_u": eng.q_u,
            "dim_h": eng.dim_h,
            "n_colors": eng.n_colors,
            "outer_method": method,
            "pareto_k_h": None,
            "steps": int(steps),
        },
    )


@register_solver("gva")
def solve_gva(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="gva", **kwargs)


@register_solver("iwvi")
def solve_iwvi(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="iwvi", **kwargs)
