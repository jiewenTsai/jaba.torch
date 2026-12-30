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
    and `iwvi` (auto-decoding / high-dim d_theta > 3 & dim_h <= 15).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, optimize, sparse, special

from .ast_eval import ast_children, ast_names, compile_ast_fn, eval_ast
from .ops import (
    ELEMENTWISE_PRIORS,
    _LOG_2PI,
    biject_block,
    compiled_kernels,
    ensure_torch_2x,
    finite_diff_hessian,
    flatten_fortran_np,
    gh_grid_nd,
    integrate_layer3_outer,
    log_prior_block,
    maybe_compile,
    outcome_loglik_safe,
    reshape_fortran,
    psis_smooth_log_weights,
    resolve_compile_flag,
    resolve_device,
)
from .sparse_hess import (
    BandedCholeskyFactor,
    eval_colored_hessian,
    grad_rows,
    greedy_distance2_coloring,
    star_coloring,
    unit_hessian,
    half_logdet,
    quad_form_from_rcm_cholesky,
    rcm_cholesky,
    sample_from_rcm_cholesky,
    solve_from_rcm_cholesky,
    unwhiten,
    whiten_gradient,
)

torch.set_default_dtype(torch.float64)

SUPPORTED_SCHEMA_MAJOR = 1
SOLVER_REGISTRY: Dict[str, Callable[..., "FitResult"]] = {}
_COLORING_CACHE: Dict[Tuple[int, bytes, bytes], List[List[int]]] = {}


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


def _loading_names(node: Any, latents: set) -> set:
    """Direct factors of a latent: at 0 their gradient vanishes (a saddle of the marginal likelihood)."""
    if not isinstance(node, dict):
        return set()
    args = node.get("args") or []
    out = set().union(*(_loading_names(a, latents) for a in args))
    # inside a native function any parent may multiply the latent
    is_product = node.get("kind") == "native" or node.get("fn") in ("*", "inprod", "%*%")
    if is_product and ast_names(node) & latents:
        for a in args:
            var = a.get("target") if a.get("kind") == "index" else a
            if isinstance(var, dict) and var.get("kind") == "var":
                out.add(str(var["name"]))
    return out - latents


def _fold_data_reductions(node: Any, data: Dict[str, torch.Tensor], device: torch.device) -> Any:
    """Graph rewrite: a reduction that reads only data (`mean(x)`) is a constant node.

    Folding it on the data as given keeps it independent of how an engine lays out the rows.
    """
    if not isinstance(node, dict):
        return node
    if node.get("kind") == "call" and node.get("fn") in ("mean", "sum", "prod"):
        names = ast_names(node)
        if names and names <= set(data):
            return {"kind": "const", "val": float(eval_ast(node, data, context="param", device=device))}
    out = dict(node)
    for key in ("args", "idx"):
        if node.get(key):
            out[key] = [_fold_data_reductions(c, data, device) for c in node[key]]
    if isinstance(node.get("target"), dict):
        out["target"] = _fold_data_reductions(node["target"], data, device)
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
    _laplace_state: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def predict_curve(
        self,
        outcome: Optional[str] = None,
        theta: Optional[Any] = None,
        level: float = 0.95,
        eta_fn: Optional[Callable[[Dict[str, torch.Tensor]], torch.Tensor]] = None,
    ) -> Dict[str, np.ndarray]:
        """Curves with intervals from this fit, by the delta method (see the engine)."""
        st = self._laplace_state
        if st is None or "engine" not in st:
            raise ValueError("predict_curve() requires a FitResult produced by cvb() with an attached Laplace state.")
        return st["engine"].predict_curve(self, outcome=outcome, theta=theta, level=level, eta_fn=eta_fn)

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

        self.outcomes = [
            {
                **ov,
                "eta_ast": _fold_data_reductions(ov["eta_ast"], self.raw_tensors, self.device),
                "extra_asts": {
                    k: _fold_data_reductions(a, self.raw_tensors, self.device)
                    for k, a in (ov.get("extra_asts") or {}).items()
                },
            }
            for ov in self.outcomes
        ]
        latents = {str(sc["var"]) for sc in self.l1_cont}
        self.loading_vars = set().union(*(_loading_names(ov["eta_ast"], latents) for ov in self.outcomes))
        h_names = {str(blk["var"]) for blk in self.l3_blocks}
        # Extra log-prior factors log f(u, h), beyond the one-block priors
        self.prior_factors = spec.get("prior_factors") or []
        h_in_factor = any(ast_names(a) & h_names for a in self.prior_factors)
        self.h_in_l2_prior = h_in_factor or any(
            ast_names(a) & h_names for blk in self.l2_blocks for a in (blk.get("arg_asts") or [])
        )
        # Edges scale -> u: p(u | scale) is unbounded at scale = 0, so (u, scale) has no joint mode
        par_names = h_names | {str(blk["var"]) for blk in self.l2_blocks}
        self.unknown_scale_vars = [
            str(blk["var"]) for blk in self.l2_blocks
            if any(
                ast_names(a) & par_names
                for a in (blk.get("arg_asts") or [])[1 if blk["dist"] in ("normal", "lognormal") else 0:]
            )
        ] + (["prior factor"] if h_in_factor else [])

        # Pack each outcome independently into [N, 1, R_ov] (supports differing lengths across outcomes)
        self.outcome_packs: Dict[str, Dict[str, Any]] = {}
        self._has_neural_ops: bool = any(
            _ast_contains_fn(ov.get("eta_ast"), ("nn_module", "nn_monotone", "nn_mlp", "log_cosh", "cosh", "cos"))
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
                    "eta_fn": compile_ast_fn(ov["eta_ast"], context="unit", plate_var=None, device=self.device, trusted_indices=True),
                    "extra_fns": {
                        ek: compile_ast_fn(east, context="unit", plate_var=None, device=self.device, trusted_indices=True)
                        for ek, east in (ov.get("extra_asts") or {}).items()
                    },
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
                    "eta_fn": compile_ast_fn(ov["eta_ast"], context="obs", plate_var=ov_plate, device=self.device, trusted_indices=True),
                    "extra_fns": {
                        ek: compile_ast_fn(east, context="obs", plate_var=ov_plate, device=self.device, trusted_indices=True)
                        for ek, east in (ov.get("extra_asts") or {}).items()
                    },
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
                    "eta_fn": compile_ast_fn(ov["eta_ast"], context="obs", plate_var=None, device=self.device, trusted_indices=True),
                    "extra_fns": {
                        ek: compile_ast_fn(east, context="obs", plate_var=None, device=self.device, trusted_indices=True)
                        for ek, east in (ov.get("extra_asts") or {}).items()
                    },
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

        # A graph that does not state its pattern (a native model): every pair of parameters may meet
        hp = spec.get("hessian_pattern") or dict(zip(("rows", "cols"), np.nonzero(np.ones((self.q_u, self.q_u)))))
        self.hess_rows = np.atleast_1d(np.asarray(hp.get("rows", []), dtype=np.int64))
        self.hess_cols = np.atleast_1d(np.asarray(hp.get("cols", []), dtype=np.int64))
        ckey = (int(self.q_u), self.hess_rows.tobytes(), self.hess_cols.tobytes())
        cached_grp = _COLORING_CACHE.get(ckey)
        if cached_grp is None:
            cached_grp = greedy_distance2_coloring(self.q_u, self.hess_rows, self.hess_cols)
            if len(_COLORING_CACHE) >= 64:
                _COLORING_CACHE.pop(next(iter(_COLORING_CACHE)))
            _COLORING_CACHE[ckey] = cached_grp
        self.color_groups = cached_grp
        self.n_colors = len(self.color_groups)
        self._groups_cache: Any = None
        self.compile_sec = time.perf_counter() - t0

    def _free_ids(self, blk: Dict[str, Any], a: int, b: int, shp: Tuple[int, ...]) -> Optional[torch.Tensor]:
        """[elements of the variable, m]: the positions in `u` that each element is made of (-1: none).

        None when every element is made of the whole block (a simplex, a correlation matrix).
        """
        n = int(np.prod(shp))
        ids = np.full(n, -1, dtype=np.int64)
        fix = blk.get("fix_vals")
        free = np.ones(n, bool) if fix is None else np.array([v is None or isinstance(v, str) or np.isnan(float(v)) for v in fix])
        if int(free.sum()) != b - a or blk["bijector"] not in ("identity", "log", "positive", "logit", "unit_interval", "interval"):
            return None
        ids[free] = np.arange(a, b)
        ax = blk.get("ordered_axis")
        if ax is None:
            sets = ids[:, None]
        else:  # an ordered element is a sum of the steps up to it
            m = np.moveaxis(ids.reshape(shp, order="F"), int(ax) - 1, -1)
            steps = np.where(np.tri(m.shape[-1], dtype=bool), m[..., None, :], -1)
            sets = np.moveaxis(steps, -2, int(ax) - 1).reshape(n, -1, order="F")
        return torch.as_tensor(sets, device=self.device)

    def _response_reads(self) -> torch.Tensor:
        """[q_u, N, K], bool: does the k-th term of `_unit_elements()` for unit i read the parameter?

        It comes from the expressions: `a[item]` read with 1, 2, ... in place of `a` gives the element that each response
        uses. Without an index (a whole vector, a matrix product, a native function), every response reads all of it.
        """
        q, N = self.q_u, self.n_units
        spans = {str(blk["var"]): (a, b, shp, self._free_ids(blk, a, b, shp)) for blk, a, b, shp in self.u_slices}
        parts = {str(blk["var"]): [x for x in (blk.get("arg_asts") or []) if blk["bijector"] == "interval"] for blk, *_ in self.u_slices}
        latents = {
            str(sc["var"]): [sc[k] for k in ("mean_ast", "sd_ast", "cov_ast", "corr_ast") if sc.get(k) is not None] for sc in self.l1_cont
        }
        rows = torch.arange(N, device=self.device)

        def reads(asts: List[Any], env: Dict[str, torch.Tensor], K: int, context: str, plate: Optional[str]) -> torch.Tensor:
            out = torch.zeros((q, N, K), dtype=torch.bool, device=self.device)

            def whole(name: str) -> None:
                if name in spans:
                    out[spans[name][0] : spans[name][1]] = True
                    for x in parts[name]:
                        walk(x, True)
                elif name in latents:
                    out.logical_or_(reads(latents[name], self.raw_tensors, 1, "unit", None))

            def walk(node: Any, mixes: bool) -> None:
                if not isinstance(node, dict):
                    return
                name = str(node["name"]) if node["kind"] == "var" else ""
                tgt = node.get("target")
                if node["kind"] == "index" and tgt["kind"] == "var" and str(tgt["name"]) in spans:
                    a, b, shp, sets = spans[str(tgt["name"])]
                    if mixes or sets is None or parts[str(tgt["name"])]:
                        whole(str(tgt["name"]))
                    else:
                        number = reshape_fortran(torch.arange(len(sets), device=self.device), shp)
                        # an index that is a class or a latent: over the classes, every element of that axis is read
                        idx = [{"kind": "slice_all"} if ast_names(ix) - set(env) else ix for ix in node["idx"]]
                        pick = compile_ast_fn({**node, "idx": idx}, context=context, plate_var=plate, device=self.device)
                        at = pick({**env, str(tgt["name"]): number}, {}, N)
                        cols = [env[x] for ix in idx for x in ast_names(ix) if env[x].ndim > 0]
                        by_obs = context == "obs" and any(c.ndim == 3 for c in cols)
                        if by_obs and at.shape[:3] == (N, 1, K):
                            at = at.reshape(N, K, -1)
                        elif by_obs and at.shape[-3:] == (N, 1, K):  # the slice comes first: alpha[ , item]
                            at = at.reshape(-1, N, K).permute(1, 2, 0)
                        elif context == "unit" and any(c.shape == (N,) for c in cols) and at.shape[0] == N:
                            at = at.reshape(N, 1, -1)
                        else:  # the same elements for every response
                            at = at.reshape(1, 1, -1).expand(N, 1, -1)
                        at = sets[at].flatten(2)
                        n, k, m = at.shape
                        hit = torch.zeros((q + 1, n, k), dtype=torch.bool, device=self.device)
                        hit[at, rows.view(-1, 1, 1), torch.arange(k, device=self.device).view(1, -1, 1)] = True
                        out.logical_or_(hit[:q])
                    for ix in node["idx"]:
                        walk(ix, mixes)
                    return
                if name:
                    whole(name)
                # these functions mix the responses, or move them to another place
                fn = node.get("fn")
                mixes = mixes or node["kind"] in ("native", "index") or fn in ("mean", "colSums", "t", "c")
                mixes = mixes or (fn in ("sum", "prod") and not by_response(node["args"][0], env))
                for k, child in enumerate(ast_children(node)):
                    walk(child, mixes or (fn == "%*%" and k == 2))  # the right-hand matrix is used by every row

            def by_response(node: Any, env: Dict[str, torch.Tensor]) -> bool:
                """`sum(x[item, 1:K])` adds up one slice for each response, not the responses."""
                if isinstance(node, dict) and node["kind"] == "index" and any(ix["kind"] == "slice_all" for ix in node["idx"]):
                    return any(x in env and env[x].ndim == 3 for ix in node["idx"] for x in ast_names(ix))
                return any(by_response(c, env) for c in ast_children(node))

            for x in asts:
                walk(x, False)
            return out

        out = []
        for d in self.l1_disc:
            out.append(reads([d["prob_ast"]], self.raw_tensors, 1, "unit", None))
        for ov in self.outcomes:
            pk = self.outcome_packs[ov["name"]]
            K = int(pk["mask"].shape[-1])
            out.append(reads([ov["eta_ast"], *(ov.get("extra_asts") or {}).values()], pk["env"], K, pk["context"], pk["plate"]))
        return torch.cat(out, dim=2)

    def _prior_links(self) -> np.ndarray:
        """[q_u, q_u], bool: do two parameters meet in one term of the prior? From the expressions of the priors."""
        q = self.q_u
        link = np.eye(q, dtype=bool)
        at = {str(blk["var"]): np.arange(a, b) for blk, a, b, _ in self.u_slices}

        def together(ids: np.ndarray) -> None:
            link[np.ix_(ids, ids)] = True

        for blk, a, b, shp in self.u_slices:
            own = np.arange(a, b)
            up = np.concatenate([own[:0], *(at[n] for x in (blk.get("arg_asts") or []) for n in sorted(ast_names(x)) if n in at)])
            together(up)
            link[np.ix_(own, up)] = link[np.ix_(up, own)] = True
            sets = self._free_ids(blk, a, b, shp)
            if sets is None or blk["dist"] not in ELEMENTWISE_PRIORS:
                together(own)
            elif sets.shape[1] > 1:
                for row in np.unique(sets.cpu().numpy(), axis=0):
                    together(row[row >= 0])
        for x in self.prior_factors:
            together(np.concatenate([np.arange(0), *(at[n] for n in sorted(ast_names(x)) if n in at)]))
        return link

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
        for factor in self.prior_factors:
            lp_u = lp_u + eval_ast(factor, param_env, context="param", device=self.device)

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

    def _eval_outcome_asts(
        self,
        pk: Dict[str, Any],
        env: Dict[str, torch.Tensor],
        l1_tensors: Optional[Dict[str, torch.Tensor]],
        n_units: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate pre-compiled outcome linear predictor and extra parameter ASTs."""
        eta_t = pk["eta_fn"](env, l1_tensors, n_units)
        extra_fns = pk["extra_fns"]
        extra_t = {ek: efn(env, l1_tensors, n_units) for ek, efn in extra_fns.items()} if extra_fns else {}
        return eta_t, extra_t

    def _unit_log_joint_cont(self, z_theta: torch.Tensor, param_env: Dict[str, torch.Tensor], **kw: Any) -> torch.Tensor:
        lp_z = -0.5 * (z_theta**2).sum(dim=2) - 0.5 * self.d_theta * _LOG_2PI
        return sum(e.sum(dim=2) for e in self._unit_elements(z_theta, param_env, **kw)) + lp_z

    def _unit_elements(
        self,
        z_theta: torch.Tensor,
        param_env: Dict[str, torch.Tensor],
        unit_idx: Optional[torch.Tensor] = None,
        disc_state: Optional[Dict[str, torch.Tensor]] = None,
        disc_spec: Optional[Dict[str, Any]] = None,
        disc_c_idx: Optional[int] = None,
        disc_A_t: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Terms of log p(y_i, class | z_i), each [B, Q, K]: one per response, and the class probability."""
        B, Q = z_theta.shape[0], z_theta.shape[1]
        l1_tensors = self._build_l1_cont_tensors(z_theta, param_env, unit_idx=unit_idx, disc_state=disc_state)
        out: List[torch.Tensor] = []

        if disc_spec is not None and disc_c_idx is not None:
            lp_c = self._eval_disc_logp_for_state(disc_spec, disc_c_idx, disc_A_t, param_env, l1_tensors, B)
            out.append(lp_c.expand(B, Q).unsqueeze(2))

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
            eta_t, extra_t = self._eval_outcome_asts(pk, sub_obs, l1_tensors, B)
            ll_elem = outcome_loglik_safe(y_t, eta_t, vmask, ov["dist"], ov["link"], extra_t)
            out.append(ll_elem.expand(B, Q, -1))
        return out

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
            H_last = unit_hessian(g, z_v)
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
            H_last = unit_hessian(g, z_v)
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
                eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, l1_tensors, self.n_units)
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
                eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, None, self.n_units)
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

    def _layer1_grids(self, frozen: Dict[str, Any]) -> List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """(nodes z [N, S, d], weights [N, S], arguments of the class) for each class of a frozen Layer 1 posterior."""
        r = frozen["r_post"]
        if frozen["mode"] == "cont":
            return [(frozen["z_grid"], r, {})]
        out, S = [], r.shape[1] // len(frozen["states"])
        for c, c_val in enumerate(frozen["states"]):
            z = frozen["z_grids"][c] if frozen["mode"] == "hybrid" else r.new_zeros((self.n_units, 1, 0))
            kw = dict(disc_state={frozen["spec_d"]["var"]: c_val}, disc_spec=frozen["spec_d"], disc_c_idx=c, disc_A_t=frozen["A_t"])
            out.append((z, r[:, c * S : (c + 1) * S], kw))
        return out

    def _response_groups(self) -> Tuple[List[torch.Tensor], Tuple[List[np.ndarray], np.ndarray], np.ndarray]:
        """Groups of parameters that no response shares, so one derivative serves the whole group.

        Returns `owner` (for each group, the parameter [N, K] that each response depends on, or -1), the coloring of
        the complete-data Hessian, and its links: two parameters are linked when a response or a prior reads both.
        """
        if self._groups_cache is None:
            reads = self._response_reads()
            owner: List[torch.Tensor] = []
            for j, mine in enumerate(reads):
                for o in owner:
                    if bool((o[mine] < 0).all()):
                        break
                else:
                    o = torch.full(mine.shape, -1, dtype=torch.long, device=self.device)
                    owner.append(o)
                o[mine] = j
            flat = reads.reshape(self.q_u, -1).to(torch.float32)
            link = ((flat @ flat.T) > 0).cpu().numpy() | self._prior_links()
            self._groups_cache = (owner, star_coloring(link), link)
        return self._groups_cache

    def _louis_hessian(self, u: np.ndarray, h: np.ndarray, z_cache: Any) -> np.ndarray:
        """Exact Hessian by Louis' identity: E[complete-data Hessian] - sum_i Cov(score_i), over the Layer 1 posterior."""
        q = self.q_u
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device)
        grids = self._layer1_grids(self._freeze_layer1_posterior(u, h, z_cache=z_cache))
        owner, (groups, hub), link = self._response_groups()
        A = np.zeros((q, len(groups)))
        cov = torch.zeros((q, q), dtype=torch.float64, device=self.device)
        seeds = torch.zeros((len(groups), q), dtype=torch.float64, device=self.device)
        for c, grp in enumerate(groups):
            seeds[c, grp] = 1.0
        picks = torch.stack([torch.bincount(o[o >= 0], minlength=q).clamp(max=1).to(torch.float64) for o in owner])
        size = sum(z.shape[1] for z, _, _ in grids) * owner[0].shape[1] if owner else 1
        chunk = max(32, int(1_500_000 // max(1, size)))
        for i0 in range(0, self.n_units, chunk):
            idx = torch.arange(i0, min(self.n_units, i0 + chunk), device=self.device)
            B = len(idx)
            u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
            env, lp_u, _ = self._unpack_env(u_t, h_t)
            loss = -lp_u if i0 == 0 else 0.0 * lp_u
            mean = torch.zeros((q, B), dtype=torch.float64, device=self.device)
            for z, r, kw in grids:
                el = torch.cat(self._unit_elements(z[idx], env, unit_idx=idx, **kw), dim=2)
                S, K, r_b = el.shape[1], el.shape[2], r[idx]
                loss = loss - (r_b.unsqueeze(2) * el).sum()
                w, g = self._prepare_double_reverse(el, u_t)
                G = torch.zeros((q * B, S), dtype=torch.float64, device=self.device)
                rows = torch.arange(B, device=self.device).unsqueeze(1).expand(B, K)
                for o, d in zip(owner, grad_rows(g, w, picks, el.numel())):
                    use = o[idx] >= 0
                    G.index_add_(0, (o[idx] * B + rows)[use], d.transpose(1, 2)[use])
                G = G.reshape(q, B, S)
                mean += (G * r_b).sum(dim=2)
                G = (G * r_b.sqrt()).reshape(q, -1)
                cov += G @ G.T
            cov -= mean @ mean.T
            g = torch.autograd.grad(loss, u_t, create_graph=True)[0]
            A += grad_rows(g, u_t, seeds, size * B).cpu().numpy().T
        H = np.zeros((q, q))
        for c, grp in enumerate(groups):
            for j in grp:
                H[link[j], j] = A[link[j], c]
        H[hub] = H[:, hub].T
        H -= cov.cpu().numpy()
        return 0.5 * (H + H.T)

    def _hessian_u(self, u: np.ndarray, h: np.ndarray, z_cache: Any) -> np.ndarray:
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.d_theta > 0 or self.C_classes > 1:
            return self._louis_hessian(u, h, z_cache)
        _, g0, _, z_ref = self.eval_neg_log_post(u, h, z_cache=z_cache, need_grad=True, newton_steps=2)

        def grad_u(u_vec: np.ndarray) -> np.ndarray:
            _, gu, _, _ = self.eval_neg_log_post(u_vec, h, z_cache=z_ref, need_grad=True, newton_steps=2)
            return gu

        return eval_colored_hessian(grad_u, u, self.hess_rows, self.hess_cols, self.color_groups, g0=g0)

    def _resolve_sparse_curvature(self, sparse_curvature: Any = "auto") -> bool:
        if isinstance(sparse_curvature, bool):
            return bool(sparse_curvature and self.q_u > 0)
        s = str(sparse_curvature or "auto").strip().lower()
        if s in ("on", "true", "1", "yes", "sparse"):
            return self.q_u > 0
        if s in ("off", "false", "0", "no", "dense"):
            return False
        if s == "auto":
            return bool(self.q_u > 128 and self.n_colors < self.q_u)
        raise ValueError(f"Unsupported sparse_curvature '{sparse_curvature}'; use 'auto', 'on', or 'off'.")

    def _assemble_colored_matvec(
        self,
        matvec_fn: Callable[[torch.Tensor], torch.Tensor],
        as_sparse: bool = False,
    ) -> Any:
        """
        Reconstruct symmetric [q_u, q_u] matrix via Distance-2 colored matrix-vector products.
        When `as_sparse=True`, returns a symmetric `scipy.sparse.csc_matrix` directly with
        zero dense `q_u x q_u` allocation.
        """
        q = self.q_u
        if q == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64) if as_sparse else np.zeros((0, 0), dtype=np.float64)
        adj: List[set[int]] = [set([i]) for i in range(q)]
        for r, c in zip(self.hess_rows, self.hess_cols):
            ri, ci = int(r), int(c)
            if 0 <= ri < q and 0 <= ci < q:
                adj[ri].add(ci)
                adj[ci].add(ri)
        if as_sparse:
            coo_r: List[int] = []
            coo_c: List[int] = []
            coo_v: List[float] = []
            for grp in self.color_groups:
                v = torch.zeros(q, dtype=torch.float64, device=self.device)
                v[grp] = 1.0
                col = matvec_fn(v).detach().cpu().numpy()
                for j in grp:
                    ji = int(j)
                    for r in adj[ji]:
                        coo_r.append(r)
                        coo_c.append(ji)
                        coo_v.append(float(col[r]))
            H_coo = sparse.coo_matrix((coo_v, (coo_r, coo_c)), shape=(q, q), dtype=np.float64)
            return (0.5 * (H_coo + H_coo.T)).tocsc()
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

    def _prior_hessian_u(self, u: np.ndarray, h: np.ndarray, as_sparse: bool = False) -> Any:
        """Exact colored prior Hessian -d^2 log p(u | h) / du^2."""
        if self.q_u == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64) if as_sparse else np.zeros((0, 0), dtype=np.float64)
        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone()
        _, lp_u, _ = self._unpack_env(u_t, h_t)
        g_prior = torch.autograd.grad(-lp_u, u_t, create_graph=True, allow_unused=True)[0]
        if g_prior is None:
            return sparse.csc_matrix((self.q_u, self.q_u), dtype=np.float64) if as_sparse else np.zeros((self.q_u, self.q_u), dtype=np.float64)

        def mv(v: torch.Tensor) -> torch.Tensor:
            hv = torch.autograd.grad((g_prior * v).sum(), u_t, retain_graph=True, allow_unused=True)[0]
            return torch.zeros_like(u_t) if hv is None else hv

        return self._assemble_colored_matvec(mv, as_sparse=as_sparse)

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
                    eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, l1_tensors, self.n_units)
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
        as_sparse: bool = False,
    ) -> Any:
        """Matrix-free colored Head-Space GGN or Louis-GGN curvature at (u, h)."""
        if self.q_u == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64) if as_sparse else np.zeros((0, 0), dtype=np.float64)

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
                eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, sl["l1"], self.n_units)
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

        return self._assemble_colored_matvec(matvec, as_sparse=as_sparse)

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
    ) -> torch.Tensor:
        """Evaluate per-unit marginal log-likelihood vector [N] with synthetic outcome override."""
        param_env, _, _ = self._unpack_env(u_t, h_t)
        p_det = {k: v.detach() for k, v in param_env.items()}
        orig_y = {ov["name"]: self.outcome_packs[ov["name"]]["env"][ov["name"]] for ov in self.outcomes}
        try:
            for nm, yt in y_override.items():
                self.outcome_packs[nm]["env"][nm] = yt

            if self.d_theta > 0 and self.C_classes == 1:
                z_hat, S_z = self._solve_unit_modes(p_det, newton_steps=8)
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
                        p_det, newton_steps=8,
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
                    eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, l1_tensors, self.n_units)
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
                eta_t, extra_t = self._eval_outcome_asts(pk, ov_env, None, self.n_units)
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
        as_sparse: bool = False,
    ) -> Any:
        """Strictly PSD Expected Observed Fisher MC via Common Random Numbers + matrix-free coloring."""
        if self.q_u == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64) if as_sparse else np.zeros((0, 0), dtype=np.float64)
        M_mc = max(1, int(fisher_mc_draws))
        rng = np.random.default_rng(int(seed) + 7919)
        gen = torch.Generator(device=self.device).manual_seed(int(seed) + 7919)

        H_prior = self._prior_hessian_u(u, h, as_sparse=as_sparse)
        u_det = torch.as_tensor(u, dtype=torch.float64, device=self.device)
        h_det = torch.as_tensor(h, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            param_det, _, _ = self._unpack_env(u_det, h_det)

        use_colored = as_sparse or ((2 * self.n_colors) < self.q_u)
        H_acc: Any = sparse.csc_matrix((self.q_u, self.q_u), dtype=np.float64) if as_sparse else np.zeros((self.q_u, self.q_u), dtype=np.float64)

        for _ in range(M_mc):
            with torch.no_grad():
                l1_sim: Optional[Dict[str, torch.Tensor]] = None
                if self.d_theta > 0 and self.C_classes == 1:
                    z_sim = torch.randn((self.n_units, 1, self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
                    l1_sim = self._build_l1_cont_tensors(z_sim, param_det)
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
                    eta_s, extra_s = self._eval_outcome_asts(pk, ov_env, l1_sim, self.n_units)
                    y_s = self._simulate_outcome_y(eta_s, pk["mask"], ov["dist"], ov["link"], extra_s, rng, gen)
                    y_override[ov["name"]] = y_s.reshape(pk["env"][ov["name"]].shape)

            u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
            unit_mll = self._eval_unit_mll_vector(u_t, h_det, y_override)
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
                H_acc = H_acc + self._assemble_colored_matvec(mv_mc, as_sparse=as_sparse)
            else:
                # one column at a time: here batched passes took 2 to 4 times as long
                cols = []
                for j in range(self.q_u):
                    cj = torch.autograd.grad(g_u[j], w_dummy, retain_graph=(j + 1 < self.q_u), allow_unused=True)[0]
                    cols.append(torch.zeros_like(unit_mll) if cj is None else cj.detach())
                G = torch.stack(cols, dim=1).cpu().numpy()  # [N, q_u]
                H_acc += G.T @ G

        H_mc = H_prior + H_acc * (1.0 / float(M_mc))
        return (0.5 * (H_mc + H_mc.T)).tocsc() if as_sparse else 0.5 * (H_mc + H_mc.T)

    def _curvature_u(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
        curvature: str = "auto",
        louis_gamma: Optional[float] = None,
        fisher_mc_draws: int = 32,
        seed: int = 1,
        sparse_curvature: Any = "auto",
    ) -> Tuple[Any, Dict[str, Any]]:
        """Dispatch Layer 2 curvature estimation in eager mode (double-backward safe)."""
        with compiled_kernels(False):
            return self._curvature_u_impl(
                u, h, z_cache=z_cache, curvature=curvature,
                louis_gamma=louis_gamma, fisher_mc_draws=fisher_mc_draws,
                seed=seed, sparse_curvature=sparse_curvature,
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
        sparse_curvature: Any = "auto",
    ) -> Tuple[Any, Dict[str, Any]]:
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
                "sparse_curvature": False,
            }

        use_sparse = self._resolve_sparse_curvature(sparse_curvature)
        curv_eff = ("louis_ggn" if self._has_neural_ops else "hessian") if curv_req == "auto" else curv_req
        if curv_eff == "hessian":
            H = self._hessian_u(u, h, z_cache)
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "hessian",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
                "sparse_curvature": False,
            }

        if curv_eff == "ggn":
            H = self._ggn_or_louis_u(u, h, z_cache=z_cache, use_louis=False, louis_gamma=0.0, as_sparse=use_sparse)
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "ggn",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
                "sparse_curvature": bool(use_sparse),
            }

        if curv_eff == "louis_ggn":
            gamma = 1.0 if louis_gamma is None else float(louis_gamma)
            H = self._ggn_or_louis_u(u, h, z_cache=z_cache, use_louis=True, louis_gamma=gamma, as_sparse=use_sparse)
            if use_sparse:
                L_sp, perm_sp, ld_sp, damp_sp = rcm_cholesky(H, min_eig=1e-6, return_info=True)
                if damp_sp > 0.0 and louis_gamma is None:
                    H_fb = self._fisher_mc_u(u, h, fisher_mc_draws=fisher_mc_draws, seed=seed, as_sparse=True)
                    L_fb, perm_fb, ld_fb, damp_fb = rcm_cholesky(H_fb, min_eig=1e-6, return_info=True)
                    return H_fb, {
                        "curvature_requested": curv_req,
                        "curvature_used": "fisher_mc",
                        "damping_added": float(damp_fb),
                        "fallback_to_fisher_mc": True,
                        "louis_gamma": gamma,
                        "fisher_mc_draws": int(fisher_mc_draws),
                        "sparse_curvature": True,
                        "banded_cholesky": isinstance(L_fb, BandedCholeskyFactor),
                        "_pre_factor": (L_fb, perm_fb, ld_fb),
                    }
                return H, {
                    "curvature_requested": curv_req,
                    "curvature_used": "louis_ggn",
                    "damping_added": float(damp_sp),
                    "fallback_to_fisher_mc": False,
                    "louis_gamma": gamma,
                    "sparse_curvature": True,
                    "banded_cholesky": isinstance(L_sp, BandedCholeskyFactor),
                    "_pre_factor": (L_sp, perm_sp, ld_sp),
                }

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
                        "sparse_curvature": False,
                    }
                damp = float(max(1e-6 - min_eig, 0.0))
                H = H + damp * np.eye(self.q_u, dtype=np.float64)
                return H, {
                    "curvature_requested": curv_req,
                    "curvature_used": "louis_ggn",
                    "damping_added": damp,
                    "fallback_to_fisher_mc": False,
                    "louis_gamma": gamma,
                    "sparse_curvature": False,
                }
            return H, {
                "curvature_requested": curv_req,
                "curvature_used": "louis_ggn",
                "damping_added": 0.0,
                "fallback_to_fisher_mc": False,
                "louis_gamma": gamma,
                "sparse_curvature": False,
            }

        H_mc = self._fisher_mc_u(u, h, fisher_mc_draws=fisher_mc_draws, seed=seed, as_sparse=use_sparse)
        return H_mc, {
            "curvature_requested": curv_req,
            "curvature_used": "fisher_mc",
            "damping_added": 0.0,
            "fallback_to_fisher_mc": False,
            "fisher_mc_draws": int(fisher_mc_draws),
            "sparse_curvature": bool(use_sparse),
        }

    def predict_curve(
        self,
        result: FitResult,
        outcome: Optional[str] = None,
        theta: Optional[Any] = None,
        level: float = 0.95,
        eta_fn: Optional[Callable[[Dict[str, torch.Tensor]], torch.Tensor]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        The predictor eta (a response curve) with its sd and interval, by the delta method at the mode `(u_hat, h_hat)`:
        var(eta) = J Sigma J', J = d eta / d u. Use it for a neural predictor: curves from draws of the weights were 2.3 times
        as wide as HMC in 6 simulated data sets, and these 1.1 to 1.2 times.

        Computes `eta_mean = eta(u_hat)`, exact Jacobian `J = d(eta)/du`, and epistemic
        variance `var_eta = diag(J Sigma_u J^T)` directly through the dense or banded RCM
        Cholesky factor (zero dense `q_u x q_u` inversion).

        For binary logit outcomes (`bernoulli(logit)`, `bernoulli_3pl`, `bernoulli_4pl`),
        returns the MacKay probit-approximated posterior predictive probability:
            `prob_mean = sigmoid(eta_mean / sqrt(1 + (pi / 8) * var_eta))`
        For `bernoulli(probit)`, returns the exact analytical probit integral
            `prob_mean = Phi(eta_mean / sqrt(1 + var_eta))`.
        For `normal` outcomes, also returns predictive `y_sd = sqrt(var_eta + sigma^2)`.
        """
        lvl = float(level)
        if not (0.0 < lvl < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level}.")
        st = result._laplace_state
        if st is None or "u_hat" not in st or "L_perm" not in st:
            raise ValueError("predict_curve() requires a FitResult from method='cvb' with Laplace state.")

        u_hat = np.asarray(st["u_hat"], dtype=np.float64).reshape(-1)
        h_hat = np.asarray(st.get("h_hat", np.zeros(self.dim_h, dtype=np.float64)), dtype=np.float64).reshape(-1)
        L_perm = st["L_perm"]
        perm = st["perm"]
        u_t = torch.as_tensor(u_hat, dtype=torch.float64, device=self.device)
        h_t = torch.as_tensor(h_hat, dtype=torch.float64, device=self.device)

        ov: Optional[Dict[str, Any]] = None
        if eta_fn is None:
            if not self.outcomes:
                raise ValueError("predict_curve(): engine has no declared outcomes and no `eta_fn` was given.")
            if outcome is None:
                ov = self.outcomes[0]
            else:
                matches = [o for o in self.outcomes if o["name"] == outcome]
                if not matches:
                    raise ValueError(f"Unknown outcome '{outcome}'; available: {[o['name'] for o in self.outcomes]}.")
                ov = matches[0]
            pk = self.outcome_packs[ov["name"]]

            l1_eval: Optional[Dict[str, torch.Tensor]] = None
            n_eval = self.n_units
            if self.d_theta > 0:
                th_src = result.unit_mean if theta is None else theta
                if th_src is None:
                    th_np = np.zeros((self.n_units, self.d_theta), dtype=np.float64)
                else:
                    th_np = np.asarray(th_src, dtype=np.float64)
                    if th_np.ndim == 1:
                        th_np = th_np.reshape(-1, 1) if self.d_theta == 1 else th_np.reshape(1, self.d_theta)
                n_eval = int(th_np.shape[0])
                l1_eval = {}
                col_off = 0
                for spec_c in self.l1_cont:
                    d_k = int(spec_c.get("n_cols", 1))
                    t_k = torch.as_tensor(th_np[:, col_off : col_off + d_k], dtype=torch.float64, device=self.device)
                    l1_eval[spec_c["var"]] = t_k.unsqueeze(1)
                    col_off += d_k

            base_env: Dict[str, torch.Tensor] = {}
            for k_env, v_env in pk["env"].items():
                if n_eval != self.n_units and isinstance(v_env, torch.Tensor) and v_env.ndim >= 3 and v_env.shape[0] == self.n_units:
                    base_env[k_env] = v_env[0:1].expand(n_eval, *v_env.shape[1:])
                else:
                    base_env[k_env] = v_env

            def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_e, _, _ = self._unpack_env(u_v, h_t)
                ev_loc = dict(base_env)
                for pname, pval in p_e.items():
                    if (self.d_theta == 0 and self.C_classes == 1) or pname not in base_env:
                        ev_loc[pname] = pval
                eta_v, _ = self._eval_outcome_asts(pk, ev_loc, l1_eval, n_eval)
                if eta_v.ndim == 3 and eta_v.shape[1] == 1:
                    eta_v = eta_v[:, 0, :]
                return eta_v
        else:
            def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_e, _, _ = self._unpack_env(u_v, h_t)
                return eta_fn(p_e)

        with compiled_kernels(False):
            with torch.no_grad():
                eta_hat_t = eta_of_u(u_t)
            out_shape = tuple(eta_hat_t.shape)
            eta_mean = eta_hat_t.detach().cpu().numpy().astype(np.float64, copy=False)
            M = int(eta_hat_t.numel())
            q = self.q_u

            if q == 0 or M == 0:
                var_eta = np.zeros(out_shape, dtype=np.float64)
            else:
                u_v = u_t.clone().requires_grad_(True)
                y_flat = eta_of_u(u_v).reshape(-1)
                if M <= q:
                    J_2d = grad_rows(y_flat, u_v, torch.eye(M, dtype=torch.float64, device=self.device), M).cpu().numpy()
                else:
                    w_d, g_u = self._prepare_double_reverse(y_flat, u_v)
                    J_2d = grad_rows(g_u, w_d, torch.eye(q, dtype=torch.float64, device=self.device), M).cpu().numpy().T
                var_1d = quad_form_from_rcm_cholesky(L_perm, perm, J_2d)
                var_eta = np.maximum(var_1d.reshape(out_shape), 0.0)

        eta_sd = np.sqrt(var_eta)
        z_crit = float(special.ndtri(0.5 * (1.0 + lvl)))
        eta_lower = eta_mean - z_crit * eta_sd
        eta_upper = eta_mean + z_crit * eta_sd

        out: Dict[str, np.ndarray] = {
            "eta_mean": eta_mean,
            "eta_sd": eta_sd,
            "eta_lower": eta_lower,
            "eta_upper": eta_upper,
        }
        if ov is not None:
            dist = str(ov.get("dist", "")).lower()
            link = str(ov.get("link", "logit")).lower()
            if dist in ("bernoulli", "bern") and link == "logit":
                denom = np.sqrt(1.0 + (math.pi / 8.0) * var_eta)
                out["prob_mean"] = special.expit(eta_mean / denom)
                out["prob_lower"] = special.expit(eta_lower)
                out["prob_upper"] = special.expit(eta_upper)
            elif dist in ("bernoulli", "bern") and link == "probit":
                denom = np.sqrt(1.0 + var_eta)
                out["prob_mean"] = special.ndtr(eta_mean / denom)
                out["prob_lower"] = special.ndtr(eta_lower)
                out["prob_upper"] = special.ndtr(eta_upper)
            elif dist in ("bernoulli_3pl", "bernoulli_4pl"):
                with torch.no_grad():
                    p_e, _, _ = self._unpack_env(u_t, h_t)
                    ev_loc = dict(base_env)
                    for pname, pval in p_e.items():
                        if pname not in base_env:
                            ev_loc[pname] = pval
                    _, extra_hat = self._eval_outcome_asts(pk, ev_loc, l1_eval, n_eval)
                g_v = extra_hat["g"]
                if g_v.ndim == 3 and g_v.shape[1] == 1:
                    g_v = g_v[:, 0, :]
                g_np = np.clip(g_v.detach().cpu().numpy(), 1e-12, 1.0 - 1e-12)
                if dist == "bernoulli_4pl":
                    u_a = extra_hat["u"]
                    if u_a.ndim == 3 and u_a.shape[1] == 1:
                        u_a = u_a[:, 0, :]
                    u_np = np.clip(u_a.detach().cpu().numpy(), 1e-12, 1.0 - 1e-12)
                else:
                    u_np = 1.0
                denom = np.sqrt(1.0 + (math.pi / 8.0) * var_eta)
                out["prob_mean"] = g_np + (u_np - g_np) * special.expit(eta_mean / denom)
                out["prob_lower"] = g_np + (u_np - g_np) * special.expit(eta_lower)
                out["prob_upper"] = g_np + (u_np - g_np) * special.expit(eta_upper)
            elif dist == "normal":
                with torch.no_grad():
                    p_e, _, _ = self._unpack_env(u_t, h_t)
                    ev_loc = dict(base_env)
                    for pname, pval in p_e.items():
                        if (self.d_theta == 0 and self.C_classes == 1) or pname not in base_env:
                            ev_loc[pname] = pval
                    _, extra_hat = self._eval_outcome_asts(pk, ev_loc, l1_eval, n_eval)
                sd_t = extra_hat.get("sd")
                if sd_t is not None:
                    if sd_t.ndim == 3 and sd_t.shape[1] == 1:
                        sd_t = sd_t[:, 0, :]
                    sig_np = np.maximum(sd_t.detach().cpu().numpy(), 1e-12)
                    out["y_sd"] = np.sqrt(var_eta + sig_np ** 2)
        return out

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
            if blk.get("init") is not None:
                u0[a:b] = blk["init"]
            elif ord_ax is not None:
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
            elif blk["bijector"] == "identity":
                loc = {"normal": blk["arg_asts"][0:1], "student_t": blk["arg_asts"][1:2]}.get(blk["dist"])
                mu_p = (self._try_eval_scalar(loc[0]) if loc else None) or 0.0
                if abs(mu_p) < 1e-8 and str(blk["var"]) in self.loading_vars:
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
    sparse_curvature: Any = "auto",
    **_: Any,
) -> FitResult:
    """3-Layer Collapsed Variational / Quadrature-Laplace Bayes solver."""
    if eng.d_theta > 0 and eng.n_gh < 3:  # the nodes are held in the gradient, which is right only when the rule is accurate
        raise ValueError(f"cvb() needs at least 3 quadrature points per latent dimension (got {eng.n_gh}); 7 or more is advised.")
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
    factor_anchor: List[Any] = [None]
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
        # Search in the coordinates x of u = u_start + H^-1/2 x, with the latest curvature H: there the loss is close to round
        fac = factor_anchor[0]

        def obj_x(x: np.ndarray):
            u_vec = u_start + (x if fac is None else unwhiten(*fac, x))
            val, gu, _, z_new = eng.eval_neg_log_post(u_vec, h_vec, z_cache=z_cur[0], need_grad=True)
            z_cur[0] = z_new
            return val, gu if fac is None else whiten_gradient(*fac, gu)

        r_u = optimize.minimize(
            obj_x, np.zeros(eng.q_u), method="L-BFGS-B", jac=True,
            options={"ftol": 1e-15, "gtol": gtol, "maxiter": maxiter},
        )
        u_star = u_start + (r_u.x if fac is None else unwhiten(*fac, r_u.x))
        z_anchor[0] = z_cur[0]
        L_perm, perm, logdet_H, c_meta = factor_at(u_star, h_vec, z_cur[0], curv_override)
        if c_meta["damping_added"] == 0.0:
            factor_anchor[0] = (L_perm, perm)
        if curv_override is None:
            last_curv_meta[0] = c_meta
        log_post_h = -float(r_u.fun) + 0.5 * eng.q_u * _LOG_2PI - 0.5 * logdet_H
        ok_u = bool(r_u.success) and c_meta["damping_added"] <= 1e-3  # a mode has positive curvature
        return log_post_h, u_star, L_perm, perm, z_cur[0], ok_u

    def factor_at(u_vec: np.ndarray, h_vec: np.ndarray, z_ref: Any, curv_override: Optional[str] = None):
        curv_use = curvature if curv_override is None else curv_override
        H_u, c_meta = eng._curvature_u(
            u_vec, h_vec, z_cache=z_ref,
            curvature=curv_use, louis_gamma=louis_gamma,
            fisher_mc_draws=fisher_mc_draws, seed=seed,
            sparse_curvature=sparse_curvature,
        )
        pre_fac = c_meta.pop("_pre_factor", None)
        if pre_fac is not None:
            L_perm, perm, logdet_H = pre_fac
        else:
            L_perm, perm, logdet_H, c_meta["damping_added"] = rcm_cholesky(H_u, return_info=True)
            c_meta["banded_cholesky"] = isinstance(L_perm, BandedCholeskyFactor)
        return L_perm, perm, logdet_H, c_meta

    def paired_draws(L_perm: Any, perm: np.ndarray) -> np.ndarray:
        eps = sample_from_rcm_cholesky(L_perm, perm, np.zeros(eng.q_u), 32, np.random.default_rng(int(seed)))
        return np.vstack([eps, -eps])

    def mean_shift(u_mode: np.ndarray, h_vec: np.ndarray, L_perm: Any, perm: np.ndarray, z_ref: Any) -> Tuple[np.ndarray, float]:
        """Shift from the mode to the mean m of the Gaussian q(u) = N(m, H^-1) that solves E_q[grad] = 0.

        Two steps of m <- m - H^-1 E_q[grad] (Khan & Rue, 2023, eq. 12, with H held), antithetic draws.
        No shift when the second step is not shorter: then the steps do not converge (a weakly identified model).
        Also returns E_q[loss] at the mode, for the test in `recentre()`.
        """
        shift = np.zeros(eng.q_u)
        if eng.q_u == 0 or last_curv_meta[0]["curvature_used"] != "hessian" or last_curv_meta[0]["damping_added"] > 0.0:
            return shift, 0.0
        draws = paired_draws(L_perm, perm)
        length, loss_mode = np.inf, None
        for _ in range(2):
            ev = [eng.eval_neg_log_post(u_mode + shift + e, h_vec, z_cache=z_ref, newton_steps=3) for e in draws]
            loss_mode = float(np.mean([v[0] for v in ev])) if loss_mode is None else loss_mode
            g = np.mean([v[1] for v in ev], axis=0)
            step = solve_from_rcm_cholesky(L_perm, perm, g)
            if not step @ g < length:
                return np.zeros(eng.q_u), loss_mode
            length = step @ g
            shift = shift - step
        return shift, loss_mode

    def recentre(
        u_mode: np.ndarray, h_vec: np.ndarray, L_perm: Any, perm: np.ndarray, z_ref: Any,
        shift: np.ndarray, loss_mode: Optional[float] = None,
    ):
        """(mean, factor of the curvature there). The mode stays when the curvature at the mean is not positive or, with
        `loss_mode`, when the variational bound -E_q[loss] - log|H| / 2 is not higher at the mean."""
        if shift.any():
            u_mean = u_mode + shift
            L_mean, perm_mean, _, meta = factor_at(u_mean, h_vec, z_ref)
            better = meta["damping_added"] == 0.0
            if better and loss_mode is not None:
                loss = np.mean([
                    eng.eval_neg_log_post(u_mean + e, h_vec, z_cache=z_ref, need_grad=False, newton_steps=3)[0]
                    for e in paired_draws(L_mean, perm_mean)
                ])
                better = loss + half_logdet(L_mean) < loss_mode + half_logdet(L_perm)
            if better:
                return u_mean, L_mean, perm_mean
        return u_mode, L_perm, perm

    if eng.dim_h == 0:
        h0 = np.zeros(0, dtype=np.float64)
        log_ev, u_hat, L_perm, perm, z_hat, ok_u = solve_layer2(h0, u_init, gtol=1e-6, maxiter=250)
        shift, loss_mode = mean_shift(u_hat, h0, L_perm, perm, z_hat)
        u_mean, L_mean, perm_mean = recentre(u_hat, h0, L_perm, perm, z_hat, shift, loss_mode)
        draws_u = sample_from_rcm_cholesky(L_mean, perm_mean, u_mean, S_draws, rng)
        draws_h = np.zeros((S_draws, 0), dtype=np.float64)
        draws_nat = eng._to_natural_batch(draws_u, draws_h)
        est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
        vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])
        unit_mean, unit_sd = eng._compute_unit_scores(u_mean, h0, z_hat)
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
                "mean_corrected": bool((u_mean != u_hat).any()),
                **last_curv_meta[0],
            },
            _laplace_state={
                "u_hat": u_hat.copy(),
                "h_hat": h0.copy(),
                "L_perm": L_perm,
                "perm": perm,
                "engine": eng,
            },
        )

    u_mode_anchor = [u_init.copy()]
    inner_failures = [0]
    inner_maxit = max(120, 2 * eng.q_u)
    # Discrete-outcome Fisher MC is piecewise-constant in h; use smooth louis_ggn
    # only to locate the outer proposal center (h_hat, H_h), then evaluate all
    # outer quadrature/PSIS nodes with the exact requested curvature.
    outer_prop_curv = "louis_ggn" if str(curvature).lower() == "fisher_mc" else None

    if eng.n_colors > 24 and eng.q_u > 0 and eng.d_theta > 0 and not eng.h_in_l2_prior:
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

        lp0, u_hat_mode, L_perm_mode, perm_mode, z_hat_mode, ok_mode = solve_layer2(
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
        H_h = finite_diff_hessian(h_hat, f0_prof, neg_profile_h, eps=5e-3, min_diag=0.25)
    else:
        def neg_marginal_h_opt(h_vec: np.ndarray) -> float:
            lp, u_s, _, _, _, _ = solve_layer2(
                h_vec, u_mode_anchor[0], gtol=1e-6, maxiter=inner_maxit, curv_override=outer_prop_curv
            )
            if np.all(np.isfinite(u_s)):
                u_mode_anchor[0] = u_s
            return -lp

        # Central differences: the bias of a forward difference grows with the data and the search would never stop
        steps = 1e-3 * np.eye(eng.dim_h)
        res_h = optimize.minimize(
            neg_marginal_h_opt, h_init, method="BFGS",
            jac=lambda h_vec: np.array([neg_marginal_h_opt(h_vec + e) - neg_marginal_h_opt(h_vec - e) for e in steps]) / 2e-3,
            options={"gtol": 5e-3, "maxiter": 25},
        )
        h_hat = res_h.x
        lp0, u_hat_mode, L_perm_mode, perm_mode, z_hat_mode, ok_mode = solve_layer2(
            h_hat, u_mode_anchor[0], gtol=1e-6, maxiter=max(180, 3 * eng.q_u), curv_override=outer_prop_curv
        )
        f0 = -lp0

        def neg_marginal_h_fixed(h_vec: np.ndarray) -> float:
            lp, _, _, _, _, _ = solve_layer2(
                h_vec, u_hat_mode, gtol=1e-6, maxiter=inner_maxit, curv_override=outer_prop_curv
            )
            return -lp

        H_h = finite_diff_hessian(h_hat, f0, neg_marginal_h_fixed, eps=3e-3, min_diag=0.25)

    shift, loss_mode = mean_shift(u_hat_mode, h_hat, L_perm_mode, perm_mode, z_hat_mode)
    u_mean_mode = recentre(u_hat_mode, h_hat, L_perm_mode, perm_mode, z_hat_mode, shift, loss_mode)[0]
    shift = u_mean_mode - u_hat_mode

    def _eval_outer_node(h_vec: np.ndarray, maxit: int):
        lp_m, u_m, L_m, p_m, z_m, ok_m = solve_layer2(h_vec, u_hat_mode, gtol=1e-6, maxiter=maxit)
        u_m, L_m, p_m = recentre(u_m, h_vec, L_m, p_m, z_m, shift)
        return lp_m, u_m, (L_m, p_m), ok_m

    def _sample_outer_node(fac_m: Any, u_m: np.ndarray, n_rows: int, rgen: np.random.Generator) -> np.ndarray:
        L_m, p_m = fac_m
        return sample_from_rcm_cholesky(L_m, p_m, u_m, n_rows, rgen)

    outer_res = integrate_layer3_outer(
        h_hat=h_hat,
        H_h=H_h,
        lp0=lp0,
        q_u=eng.q_u,
        eval_node=_eval_outer_node,
        sample_node=_sample_outer_node,
        outer_method=outer_method,
        outer_gh=outer_gh,
        M_psis=M_psis,
        k_stop=k_stop,
        S_draws=S_draws,
        rng=rng,
        k_stop_hint="Fallback: run fit(g, jaba.rcpp::gibbs()).",
    )
    draws_u = outer_res["draws_u"]
    draws_h = outer_res["draws_h"]
    log_ev = outer_res["log_evidence"]
    use_method = outer_res["outer_method"]
    M = outer_res["outer_nodes"]
    pareto_k = outer_res["pareto_k_h"]
    inner_failures[0] += outer_res["inner_failures"]

    draws_nat = eng._to_natural_batch(draws_u, draws_h)
    est = draws_nat.mean(axis=0)
    vc = np.cov(draws_nat, rowvar=False)
    if draws_nat.shape[1] == 1:
        vc = np.array([[float(vc)]])

    unit_mean, unit_sd = eng._compute_unit_scores(u_mean_mode, h_hat, z_hat_mode)
    # The gradient in h is a forward difference whose bias grows with the information in the data, so
    # measure what is left of it in posterior sds: g' H^-1 g is the squared distance to the mode
    g_h = np.asarray(res_h.jac, dtype=np.float64)[-eng.dim_h:]
    outer_ok = bool(
        (res_h.success or g_h @ np.linalg.solve(H_h, g_h) < 0.05)
        and np.linalg.eigvalsh(H_h)[0] > 0.0 and ok_mode and np.isfinite(log_ev)
    )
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
            "mean_corrected": bool((u_mean_mode != u_hat_mode).any()),
            **last_curv_meta[0],
        },
        _laplace_state={
            "u_hat": u_hat_mode.copy(),
            "h_hat": h_hat.copy(),
            "L_perm": L_perm_mode,
            "perm": perm_mode,
            "engine": eng,
        },
    )

# Register `iwvi` and re-export its parts (examples/plugins/ shows how to add solvers of your own)
from .solvers_vi import (  # noqa: E402,F401
    _adaptive_gvaq_maxiter,
    _build_encoder_features,
    _compute_schur_vcov,
    _compute_schur_vcov_impl,
    _detect_item_sliced_schur,
    _eval_gvaq_fg,
    _is_eta_affine_in_theta,
    _phi_dim,
    _sobol_normal_particles,
    _solve_iwvi_gh,
    _solve_vi_core,
    _unit_elbo_1d_gh,
    _unpack_phi,
    _vi_cond_coloring,
    _vi_unit_scores,
    solve_amvi,
    solve_gvaq,
    solve_iwvi,
)

register_solver("iwvi")(solve_iwvi)
