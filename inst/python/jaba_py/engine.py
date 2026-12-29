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
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, optimize

from .ast_eval import eval_ast
from .ops import (
    _LOG_2PI,
    biject_block,
    compiled_kernels,
    ensure_torch_2x,
    flatten_fortran_np,
    gh_grid_nd,
    log_prior_block,
    maybe_compile,
    outcome_loglik_safe,
    psis_smooth_log_weights,
    resolve_compile_flag,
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
            "pyjaba: spec is marked certified=False (non-GLLVAM graph); use a general MCMC fallback such as jaba.rcpp::gibbs()."
        )
    for req_key in ("counts", "outcomes", "layer1_cont", "layer1_disc", "layer2_u", "layer3_h"):
        if req_key not in spec:
            raise ValueError(f"pyjaba: spec missing required key '{req_key}'.")


def load_data_bin(bin_path: str, manifest: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Read lossless little-endian Fortran-order float64/int32 arrays packed by jaba.graph::graph_gllvam_spec()."""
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


def _ast_contains_fn(node: Any, names: Tuple[str, ...]) -> bool:
    """Return True if a serialized JSON AST tree contains a call to any function in `names`."""
    if not isinstance(node, dict):
        return False
    if node.get("kind") == "call" and node.get("fn") in names:
        return True
    for key in ("args", "idx"):
        seq = node.get(key)
        if isinstance(seq, list) and any(_ast_contains_fn(c, names) for c in seq):
            return True
    tgt = node.get("target")
    if isinstance(tgt, dict) and _ast_contains_fn(tgt, names):
        return True
    return False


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
        ensure_torch_2x()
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
                "encode attributes into one categorical latent c or use jaba.rcpp::gibbs()."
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

        # Natural parameter names in Fortran column-major order (matching jaba.graph)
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
        self._has_neural_ops: bool = any(
            _ast_contains_fn(ov.get("eta_ast"), ("nn_monotone", "nn_mlp", "log_cosh", "cosh", "cos"))
            for ov in self.outcomes
        )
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
                starts = np.zeros(self.n_units + 1, dtype=np.int64)
                np.cumsum(counts_u, out=starts[1:])
                pos_in_unit = np.arange(n_ov, dtype=np.int64) - np.repeat(starts[:-1], counts_u)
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
        self._max_r_ov = max((int(pk["r_max"]) for pk in self.outcome_packs.values()), default=1)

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
        unit_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with compiled_kernels(False):
            return self._solve_unit_modes_impl(
                param_env_det, z_init=z_init, newton_steps=newton_steps,
                disc_state=disc_state, disc_spec=disc_spec, disc_c_idx=disc_c_idx,
                disc_A_t=disc_A_t, unit_idx=unit_idx,
            )

    def _solve_unit_modes_impl(
        self,
        param_env_det: Dict[str, torch.Tensor],
        z_init: Optional[torch.Tensor] = None,
        newton_steps: int = 6,
        disc_state: Optional[Dict[str, torch.Tensor]] = None,
        disc_spec: Optional[Dict[str, Any]] = None,
        disc_c_idx: Optional[int] = None,
        disc_A_t: Optional[torch.Tensor] = None,
        unit_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_b = int(unit_idx.numel()) if unit_idx is not None else self.n_units
        z = (
            torch.zeros((n_b, self.d_theta), dtype=torch.float64, device=self.device)
            if z_init is None
            else z_init.detach().clone()
        )
        if self.d_theta == 1:
            h2_last = None
            converged_early = False
            for _ in range(newton_steps):
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint_cont(
                    z_v.unsqueeze(1), param_env_det, unit_idx=unit_idx,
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
                    z_v.unsqueeze(1), param_env_det, unit_idx=unit_idx,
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
                z_v.unsqueeze(1), param_env_det, unit_idx=unit_idx,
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
                z_v.unsqueeze(1), param_env_det, unit_idx=unit_idx,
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
                raise RuntimeError(f"cvb() quadrature Layer 1 requires d_theta <= 3 (got {self.d_theta}); use iwvi(), gvaq(), or gva().")
            q_tot = int(self.Z_t.shape[0])
            # Automatic unit chunking prevents multi-GB peaks on 3D quadrature (Q = 729..1331) or large N
            if self.n_units * q_tot * self._max_r_ov > 1_500_000 and self.n_units > 64:
                chunk_n = max(32, int(1_500_000 // max(1, q_tot * self._max_r_ov)))
                targets = ([u_t] if self.q_u > 0 else []) + ([h_t] if self.dim_h > 0 else [])
                gu_acc = np.zeros(self.q_u, dtype=np.float64)
                gh_acc = np.zeros(self.dim_h, dtype=np.float64)
                neg_prior = -(lp_u + lp_h)
                total_nll_val = float(neg_prior.item())
                if need_grad and targets:
                    gp0 = torch.autograd.grad(neg_prior, targets, allow_unused=True)
                    gi = 0
                    if self.q_u > 0:
                        if gp0[gi] is not None:
                            gu_acc += gp0[gi].detach().cpu().numpy()
                        gi += 1
                    if self.dim_h > 0 and gp0[gi] is not None:
                        gh_acc += gp0[gi].detach().cpu().numpy()
                p_det = {k: v.detach() for k, v in param_env.items()}
                del param_env, lp_u, lp_h, neg_prior
                z_out_chunks: List[torch.Tensor] = []
                for i0 in range(0, self.n_units, chunk_n):
                    i1 = min(self.n_units, i0 + chunk_n)
                    idx = torch.arange(i0, i1, dtype=torch.long, device=self.device)
                    z_init_c = z_cache[i0:i1] if isinstance(z_cache, torch.Tensor) else None
                    z_hat_c, S_z_c = self._solve_unit_modes(
                        p_det, z_init=z_init_c, newton_steps=newton_steps, unit_idx=idx
                    )
                    z_out_chunks.append(z_hat_c)
                    log_det_S_c = torch.log(torch.diagonal(S_z_c, dim1=1, dim2=2)).sum(dim=1)
                    z_grid_c = z_hat_c.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z_c, self.Z_t)
                    if need_grad:
                        u_c = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(self.q_u > 0)
                        h_c = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone().requires_grad_(self.dim_h > 0)
                        p_env_c, _, _ = self._unpack_env(u_c, h_c)
                        lj_c = self._unit_log_joint_cont(z_grid_c, p_env_c, unit_idx=idx)
                        mll_c = torch.logsumexp(lj_c + self.lw_adj_t.unsqueeze(0) + log_det_S_c.unsqueeze(1), dim=1)
                        nll_c = -torch.where(self.has_obs_unit[idx], mll_c, torch.zeros_like(mll_c)).sum()
                        total_nll_val += float(nll_c.item())
                        t_c = ([u_c] if self.q_u > 0 else []) + ([h_c] if self.dim_h > 0 else [])
                        if t_c:
                            gc = torch.autograd.grad(nll_c, t_c, allow_unused=True)
                            gi = 0
                            if self.q_u > 0:
                                if gc[gi] is not None:
                                    gu_acc += gc[gi].detach().cpu().numpy()
                                gi += 1
                            if self.dim_h > 0 and gc[gi] is not None:
                                gh_acc += gc[gi].detach().cpu().numpy()
                    else:
                        with torch.no_grad():
                            lj_c = self._unit_log_joint_cont(z_grid_c, p_det, unit_idx=idx)
                            mll_c = torch.logsumexp(lj_c + self.lw_adj_t.unsqueeze(0) + log_det_S_c.unsqueeze(1), dim=1)
                            nll_c = -torch.where(self.has_obs_unit[idx], mll_c, torch.zeros_like(mll_c)).sum()
                            total_nll_val += float(nll_c.item())
                return total_nll_val, gu_acc, gh_acc, torch.cat(z_out_chunks, dim=0)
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
                raise RuntimeError(f"cvb() hybrid Layer 1 requires d_theta <= 3 (got {self.d_theta}); use jaba.rcpp::gibbs().")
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
                elif ov["dist"] in ("categorical", "cat"):
                    if eta_t.requires_grad:
                        eta_s = torch.where(pk["mask"].unsqueeze(-1), eta_t, torch.zeros_like(eta_t))
                        w_base = (r_b * pk["mask"].to(torch.float64)).unsqueeze(-1).detach()
                        if ov["link"] == "logit":
                            p_det = torch.softmax(eta_s.detach(), dim=-1)
                            head_terms.append({
                                "kind": "softmax_ggn",
                                "tensor": eta_t,
                                "probs": p_det,
                                "weight": w_base,
                                "cache": self._prepare_double_reverse(eta_t, u_t),
                            })
                        else:
                            p_det = torch.clamp(eta_s.detach(), min=1e-12)
                            head_terms.append({
                                "kind": "diag",
                                "tensor": eta_t,
                                "weight": (w_base / p_det).detach(),
                                "cache": self._prepare_double_reverse(eta_t, u_t),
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
                elif ht["kind"] == "softmax_ggn":
                    jv = self._double_reverse_jvp(ht["tensor"], u_t, v, g_u_cache=ht["cache"])
                    p_det = ht["probs"]
                    # Exact multinomial Fisher-GGN matvec: (diag(p) - p p^T) jv
                    dot_p = (p_det * jv).sum(dim=-1, keepdim=True)
                    wj = (ht["weight"] * (p_det * jv - p_det * dot_p)).detach()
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
        """Dispatch Layer 2 curvature estimation in eager mode (double-backward safe)."""
        with compiled_kernels(False):
            return self._curvature_u_impl(
                u, h, z_cache=z_cache, curvature=curvature,
                louis_gamma=louis_gamma, fisher_mc_draws=fisher_mc_draws, seed=seed,
            )

    def _curvature_u_impl(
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

        curv_eff = ("louis_ggn" if self._has_neural_ops else "hessian") if curv_req == "auto" else curv_req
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
        compile_opt = kwargs.get("compile", "auto")
        n_obs_tot = int(sum(int(ov.get("n_obs", 0)) for ov in self.outcomes))
        steps_hint = int(kwargs.get("steps", 0) or kwargs.get("maxiter", 0) or 0)
        use_compile = resolve_compile_flag(compile_opt, n_obs=n_obs_tot, steps=steps_hint, device=self.device)
        kwargs_call = dict(kwargs)
        kwargs_call["_use_compile"] = use_compile
        with compiled_kernels(use_compile):
            res = SOLVER_REGISTRY[method](self, **kwargs_call)
        res.diagnostics["torch_version"] = str(torch.__version__)
        res.diagnostics["torch_compile"] = bool(use_compile)
        return res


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
        "curvature_used": (
            ("louis_ggn" if eng._has_neural_ops else "hessian")
            if str(curvature).lower() == "auto"
            else str(curvature).lower()
        ),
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

    def _ast_uses_any(node: Any, names_set: set) -> bool:
        if not isinstance(node, dict):
            return False
        k = node.get("kind")
        if k == "var":
            return str(node.get("name", "")) in names_set
        if k == "index":
            if _ast_uses_any(node.get("target"), names_set):
                return True
            return any(_ast_uses_any(ix, names_set) for ix in (node.get("idx") or []))
        if k == "call":
            return any(_ast_uses_any(a, names_set) for a in (node.get("args") or []))
        return False

    h_var_names = {str(blk["var"]) for blk in eng.l3_blocks}
    h_in_l2_prior = any(
        _ast_uses_any(arg_ast, h_var_names)
        for blk in eng.l2_blocks
        for arg_ast in (blk.get("arg_asts") or [])
    )

    if eng.n_colors > 24 and eng.q_u > 0 and eng.d_theta > 0 and not h_in_l2_prior:
        # Fast joint analytic L-BFGS-B over (u, h) avoids repeated expensive dense Hessians
        # during the outer mode search (Quick Win 3: rescues large-J cvb()).
        z_joint = [z_anchor[0]]

        def neg_joint_uh(x_vec: np.ndarray):
            u_v = x_vec[: eng.q_u]
            h_v = x_vec[eng.q_u :]
            val, gu, gh, z_new = eng.eval_neg_log_post(u_v, h_v, z_cache=z_joint[0], need_grad=True)
            z_joint[0] = z_new
            return val, np.concatenate([gu, gh])

        x0_uh = np.concatenate([u_init, h_init])
        r_uh = optimize.minimize(
            neg_joint_uh, x0_uh, method="L-BFGS-B", jac=True,
            options={"ftol": 1e-9, "gtol": 1e-4, "maxiter": max(150, 2 * eng.q_u)},
        )
        u_mode_anchor[0] = r_uh.x[: eng.q_u].copy()
        h_hat = r_uh.x[eng.q_u :].copy()
        z_anchor[0] = z_joint[0]
        res_h = r_uh

        lp0, u_hat_mode, _, _, z_hat_mode, ok_mode = solve_layer2(
            h_hat, u_mode_anchor[0], gtol=1e-6, maxiter=max(180, 3 * eng.q_u), curv_override=outer_prop_curv
        )
        f0 = -lp0

        # Profile curvature for outer proposal center S_h (avoids 2*dim_h dense Hessians)
        def neg_profile_h(h_vec: np.ndarray) -> float:
            z_loc = [z_hat_mode]
            def obj_u_loc(u_vec: np.ndarray):
                val, gu, _, z_new = eng.eval_neg_log_post(u_vec, h_vec, z_cache=z_loc[0], need_grad=True)
                z_loc[0] = z_new
                return val, gu
            r_loc = optimize.minimize(
                obj_u_loc, u_hat_mode.copy(), method="L-BFGS-B", jac=True,
                options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 60},
            )
            return float(r_loc.fun)

        f0_prof = neg_profile_h(h_hat)
        H_h = np.zeros((eng.dim_h, eng.dim_h), dtype=np.float64)
        eps_h = 5e-3
        for i in range(eng.dim_h):
            ei = np.zeros(eng.dim_h)
            ei[i] = eps_h
            fp = neg_profile_h(h_hat + ei)
            fm = neg_profile_h(h_hat - ei)
            H_h[i, i] = max((fp - 2.0 * f0_prof + fm) / (eps_h**2), 0.25)
            for j in range(i + 1, eng.dim_h):
                ej = np.zeros(eng.dim_h)
                ej[j] = eps_h
                fpp = neg_profile_h(h_hat + ei + ej)
                fpm = neg_profile_h(h_hat + ei - ej)
                fmp = neg_profile_h(h_hat - ei + ej)
                fmm = neg_profile_h(h_hat - ei - ej)
                H_h[i, j] = H_h[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps_h**2)
    else:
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
                "Fallback: run fit(g, jaba.rcpp::gibbs())."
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
            eta = eval_ast(
                ov["eta_ast"], sub_obs, context=pk["context"], plate_var=pk["plate"],
                l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=eng.device,
            )  # [B, P, R_ov]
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
        eta_basis = eval_ast(
            ov["eta_ast"], sub_obs, context=pk["context"], plate_var=pk["plate"],
            l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=eng.device,
        )  # [B, 1 + d, R_ov]
        eta_mean = eta_basis[:, 0:1, :]
        eta_delta = eta_basis[:, 1:, :] - eta_mean
        eta_sd = torch.sqrt((eta_delta ** 2).sum(dim=1, keepdim=True) + 1e-16)
        eta_gh = eta_mean + eta_sd * gh_x_v  # [B, Q_gh, R_ov]

        extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
        extra_t = {
            ek: eval_ast(
                east, sub_obs, context=pk["context"], plate_var=pk["plate"],
                l1_tensors=l1_tensors, n_units=B, r_max=pk["r_max"], device=eng.device,
            )
            for ek, east in extra_dict.items()
        }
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
                eta_b = eval_ast(
                    ov["eta_ast"], sub_j, context=pk["context"], plate_var=pk["plate"],
                    l1_tensors=l1_tensors, n_units=B_c, r_max=1, device=eng.device,
                )
                eta_m = eta_b[:, 0:1, :]
                eta_sd = torch.sqrt(((eta_b[:, 1:, :] - eta_m) ** 2).sum(dim=1, keepdim=True) + 1e-16)
                eta_gh = eta_m + eta_sd * gh_x_v
                extra_j = {
                    ek: eval_ast(
                        east, sub_j, context=pk["context"], plate_var=pk["plate"],
                        l1_tensors=l1_tensors, n_units=B_c, r_max=1, device=eng.device,
                    )
                    for ek, east in extra_asts.items()
                }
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

    full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
    r_phi = _phi_dim(eng.d_theta, full_cov)
    p_psi = eng.q_u + eng.dim_h

    u_init, h_init = eng._smart_init()
    u_param = torch.tensor(u_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.q_u > 0))
    h_param = torch.tensor(h_init, dtype=torch.float64, device=eng.device, requires_grad=(eng.dim_h > 0))
    phi_init_np = np.zeros((eng.n_units, r_phi), dtype=np.float64)
    phi_init_np[:, eng.d_theta : 2 * eng.d_theta] = -0.3
    phi_param = torch.tensor(phi_init_np, dtype=torch.float64, device=eng.device, requires_grad=True)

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

    # Freeze CRN draws for uncertainty quantification
    K_eval = max(32 if not use_iw_bound else 16, K_mc)
    eps_h = torch.randn((eng.n_units, K_eval, eng.d_theta), generator=gen, dtype=torch.float64, device=eng.device)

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

    # iwvi(K > 1) logsumexp over fixed small-K particles collapses q_i onto 1 particle if polished;
    # default se="auto" uses Schur for linear ELBO (gva / iwvi(K=1)) and cond_hess for iwvi(K>1).
    use_schur = (se == "schur") or (
        se == "auto" and (not use_iw_bound) and eng.d_theta <= 6 and (eng.n_units * r_phi) <= 25000 and p_psi <= 300
    )

    u_hat = u_param.detach().cpu().numpy()
    h_hat = h_param.detach().cpu().numpy()
    psi_hat = np.concatenate([u_hat, h_hat])
    phi_hat = phi_param.detach().cpu().numpy()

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
        final_elbo = float((-neg_crn_obj(psi_det_t, phi_det_t)).item())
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


@register_solver("gva")
def solve_gva(eng: GLLVAMPyTorchEngine, **kwargs: Any) -> FitResult:
    return _solve_vi_core(eng, method="gva", **kwargs)


@register_solver("iwvi")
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


@register_solver("gvaq")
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
        # Fallback fast diagonal/conditional Hessian
        psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
        nll = neg_gvaq_elbo(psi_t, phi_det)
        g_psi = torch.autograd.grad(nll, psi_t, create_graph=True)[0]
        H_p = np.zeros((p_psi, p_psi), dtype=np.float64)
        for m in range(p_psi):
            H_p[m] = torch.autograd.grad(g_psi[m], psi_t, retain_graph=(m < p_psi - 1))[0].detach().cpu().numpy()
        L_perm, perm, _ = rcm_cholesky(0.5 * (H_p + H_p.T))
        draws_psi = sample_from_rcm_cholesky(L_perm, perm, psi_hat, S_draws, rng)
        draws_u, draws_h = draws_psi[:, : eng.q_u], draws_psi[:, eng.q_u :]
        se_meta = {"se_method": "naive_hess"}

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


@register_solver("amvi")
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
    D_in = int(X_feat.shape[1])
    h_dim = max(16, int(hidden))
    encoder = nn.Sequential(
        nn.Linear(D_in, h_dim, dtype=torch.float64),
        nn.LayerNorm(h_dim, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(h_dim, h_dim, dtype=torch.float64),
        nn.LayerNorm(h_dim, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(h_dim, r_phi, dtype=torch.float64),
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
            phi_b = encoder_fwd(X_feat[b_idx])
        else:
            b_idx = obs_units if n_active < eng.n_units else None
            scale_n = 1.0
            phi_b = encoder_fwd(X_feat[b_idx] if b_idx is not None else X_feat)
        mu_b, lsd_b, L_b = _unpack_phi(phi_b, eng.d_theta, full_cov)
        u_elbo = _unit_elbo_1d_gh(eng, mu_b, lsd_b, L_b, p_e, gh_x, gh_w, unit_idx=b_idx)
        elbo = u_elbo.sum() * scale_n + lp_u + lp_h
        (-elbo).backward()
        torch.nn.utils.clip_grad_norm_(opt_params, max_norm=20.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        phi_enc = encoder(X_feat).detach()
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
        psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
        nll = neg_gvaq_elbo(psi_t, phi_det)
        g_psi = torch.autograd.grad(nll, psi_t, create_graph=True)[0]
        H_p = np.zeros((p_psi, p_psi), dtype=np.float64)
        for m in range(p_psi):
            H_p[m] = torch.autograd.grad(g_psi[m], psi_t, retain_graph=(m < p_psi - 1))[0].detach().cpu().numpy()
        L_perm, perm, _ = rcm_cholesky(0.5 * (H_p + H_p.T))
        draws_psi = sample_from_rcm_cholesky(L_perm, perm, psi_hat, S_draws, rng)
        draws_u, draws_h = draws_psi[:, : eng.q_u], draws_psi[:, eng.q_u :]
        se_meta = {"se_method": "naive_hess"}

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

    return FitResult(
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
            **se_meta,
        },
    )
