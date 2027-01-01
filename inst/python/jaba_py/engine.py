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
    `mml` (the same Layer 1, u and h at one point, no priors), and `iwvi` (a normal distribution for each unit, any d_theta).
"""

from __future__ import annotations

import copy
import inspect
import math
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Tuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, special

from .ast_eval import ast_children, ast_names, compile_ast_fn, eval_ast
from .ops import (
    _LOG_2PI,
    biject_block,
    bijector_facts,
    compiled_kernels,
    ensure_torch_2x,
    gh_grid_nd,
    log_prior_block,
    outcome_loglik_safe,
    prior_facts,
    reshape_fortran,
    resolve_compile_flag,
    resolve_device,
)
from .marginal import Marginal, Units
from .rows import Rows
from .shared_nodes import POSTERIOR_REACH, SharedNodes
from .sparse_hess import (
    distance2_coloring,
    whiten_gradient,
    Coloring,
    unit_hessian,
)

torch.set_default_dtype(torch.float64)

SUPPORTED_SCHEMA_MAJOR = 1
RENAMED_ARGUMENTS = {
    "points": "n_points", "n_gh": "n_points", "gh_points": "n_points", "outer_gh": "outer_n_points", "S": "draws", "S_draws": "draws",
    "M": "outer_draws", "M_psis": "outer_draws", "steps": "max_iter", "maxiter": "max_iter",
    "batch": "batch_size", "threads": "num_threads",
}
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


def split_location(blk: Dict[str, Any]) -> Tuple[Optional[Any], List[Any]]:
    """The arguments of a prior: the one that only moves it (None: it has none) and the others, as its registration says."""
    args, at = list(blk.get("arg_asts") or []), prior_facts(blk["dist"])[0]
    return (None, args) if at is None or at >= len(args) else (args[at], args[:at] + args[at + 1 :])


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
            raise ValueError("predict_curve() needs a fit with parameters = 'normal'.")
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
        n_points: int = 11,
        num_threads: int = 1,
        device: str = "cpu",
    ):
        ensure_torch_2x()
        if num_threads is not None and int(num_threads) > 0:
            torch.set_num_threads(int(num_threads))
        t0 = time.perf_counter()
        validate_spec(spec)
        self.device = resolve_device(device)
        self.spec = spec
        self.use_compile = False  # `fit()` decides
        self.n_points = int(n_points)
        self.counts = spec["counts"]
        self.d_theta = int(self.counts["d_theta"])
        self.C_classes = int(self.counts["C_classes"])
        self.n_units = int(self.counts["n_units"])
        self.n_obs = int(self.counts["n_obs"])
        self.primary_plate = spec.get("primary_plate")

        self.outcomes = spec["outcomes"]
        self.l1_cont = spec["layer1_cont"]
        self.l1_disc = spec["layer1_disc"]

        if len(self.l1_disc) > 1:
            raise NotImplementedError(
                "Joint multi-variable discrete Layer 1 models are not yet supported in pyjaba v0.1.0; "
                "encode attributes into one categorical latent c or use jaba.rcpp::gibbs()."
            )

        self._set_layers(spec["layer2_u"], spec["layer3_h"])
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

        self.sampled = 0  # nodes of `sample_nodes()`
        if 1 <= self.d_theta <= 3:
            Z_np, lw_np = gh_grid_nd(self.d_theta, self.n_points)
            log_phi_np = -0.5 * np.sum(Z_np**2, axis=1) - 0.5 * self.d_theta * _LOG_2PI
            self.Z_t = torch.as_tensor(Z_np, dtype=torch.float64, device=self.device)
            self.lw_adj_t = torch.as_tensor(lw_np - log_phi_np, dtype=torch.float64, device=self.device)
        else:
            self.Z_t = None
            self.lw_adj_t = None

        self.compile_sec = time.perf_counter() - t0

    def _set_layers(self, l2_blocks: List[Dict[str, Any]], l3_blocks: List[Dict[str, Any]]) -> None:
        """Which variables are u and which are h, and where their numbers are."""
        self.l2_blocks, self.l3_blocks = l2_blocks, l3_blocks
        self.q_u, self.dim_h = (sum(int(blk["unc_dim"]) for blk in blks) for blks in (l2_blocks, l3_blocks))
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

        h_names = {str(blk["var"]) for blk in self.l3_blocks}
        # Extra log-prior factors log f(u, h), beyond the one-block priors
        self.prior_factors = self.spec.get("prior_factors") or []
        h_in_factor = any(ast_names(a) & h_names for a in self.prior_factors)
        self.h_in_l2_prior = h_in_factor or any(
            ast_names(a) & h_names for blk in self.l2_blocks for a in (blk.get("arg_asts") or [])
        )
        # Edges scale -> u: p(u | scale) is unbounded at scale = 0, so (u, scale) has no joint mode
        par_names = h_names | {str(blk["var"]) for blk in self.l2_blocks}
        self.unknown_scale_vars = [
            str(blk["var"]) for blk in self.l2_blocks if any(ast_names(a) & par_names for a in split_location(blk)[1])
        ] + (["prior factor"] if h_in_factor else [])
        self._groups_cache: Any = None
        for name in ("coloring", "_shared", "_units"):
            self.__dict__.pop(name, None)

    def sample_nodes(self, K: int, seed: int) -> "GLLVAMPyTorchEngine":
        """The same model with K quasi-random nodes for each unit in place of a grid, for any number of latent variables.

        They come from the normal distribution around the posterior mode of the unit and get importance weights, so all that is
        built on `_own_nodes()` works as with quadrature. Each unit has its own shift of the points.
        """
        from .solvers_vi import _shifted_sobol

        eng = copy.copy(self)
        eng.sampled = 2 * max(1, (int(K) + 1) // 2)
        eng.Z_t = _shifted_sobol(self.n_units, eng.sampled, self.d_theta, seed, self.device)
        eng.lw_adj_t = 0.5 * (eng.Z_t ** 2).sum(dim=2) + 0.5 * self.d_theta * _LOG_2PI - math.log(eng.sampled)
        eng._set_layers(self.l2_blocks, self.l3_blocks)
        return eng

    jacobian = True  # see `_unpack_env()`

    def one_point(self, normal: Sequence[str] = ()) -> "GLLVAMPyTorchEngine":
        """The same model with only the random effects in u, the variables whose prior reads another parameter, and those in `normal`.

        All others move to h, the outermost layer, which can be one point. A random effect has no joint mode with its own sd, so
        it stays a distribution.
        """
        if self.prior_factors:
            raise ValueError("One point for the parameters does not work with an extra prior factor. Use parameters = 'normal'.")
        names = {str(blk["var"]) for blk in [*self.l2_blocks, *self.l3_blocks]}
        unknown = sorted(set(normal) - {str(blk["var"]) for blk in self.l2_blocks})
        if unknown:
            raise ValueError(f"`{unknown[0]}` cannot get a normal distribution of its own; the parameters are {', '.join(str(b['var']) for b in self.l2_blocks)}.")
        spread = [str(blk["var"]) in normal or any(ast_names(a) & names for a in (blk.get("arg_asts") or [])) for blk in self.l2_blocks]
        eng = copy.copy(self)
        eng._set_layers(
            [blk for blk, r in zip(self.l2_blocks, spread) if r], [*self.l3_blocks, *(blk for blk, r in zip(self.l2_blocks, spread) if not r)],
        )
        return eng

    @cached_property
    def coloring(self) -> Coloring:
        """Where the Hessian of `u` can be nonzero, with theta integrated out, and its groups of columns.

        Two parameters meet when the responses of one unit, or one term of the prior, read both.
        """
        meet = self._prior_links()
        for part in self._response_reads(by_unit=True).squeeze(2).to(torch.float32).split(4096, dim=1):
            meet |= ((part @ part.T) > 0).cpu().numpy()
        return distance2_coloring(meet)

    def _slices(self, with_h: bool) -> List[Tuple[Dict[str, Any], int, int, Tuple[int, ...]]]:
        """(block, start, end, shape) in u, or in (u, h)."""
        return self.u_slices + with_h * [(blk, a + self.q_u, b + self.q_u, shp) for blk, a, b, shp in self.h_slices]

    def _free_ids(self, blk: Dict[str, Any], a: int, b: int, shp: Tuple[int, ...]) -> Optional[torch.Tensor]:
        """[elements of the variable, m]: the positions in `u` that each element is made of (-1: none).

        None when every element is made of the whole block (a simplex, a correlation matrix).
        """
        n = int(np.prod(shp))
        ids = np.full(n, -1, dtype=np.int64)
        fix = blk.get("fix_vals")
        free = np.ones(n, bool) if fix is None else np.array([v is None or isinstance(v, str) or np.isnan(float(v)) for v in fix])
        if int(free.sum()) != b - a or not bijector_facts(blk["bijector"])[1]:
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

    def _response_reads(self, by_unit: bool = False, with_h: bool = False) -> torch.Tensor:
        """[q_u, N, K], bool: does the k-th term of `_unit_elements()` for unit i read the parameter?

        With `by_unit`, [q_u, N, 1]: does any term? With `with_h`, [q_u + dim_h, N, K]: the numbers of h after those of u.

        It comes from the expressions: `a[item]` read with 1, 2, ... in place of `a` gives the element that each response
        uses. Without an index (a whole vector, a matrix product, a native function), every response reads all of it.
        """
        slices, N = self._slices(with_h), self.n_units
        q = self.q_u + with_h * self.dim_h
        spans = {str(blk["var"]): (a, b, shp, self._free_ids(blk, a, b, shp)) for blk, a, b, shp in slices}
        parts = {str(blk["var"]): [x for x in (blk.get("arg_asts") or []) if blk["bijector"] == "interval"] for blk, *_ in slices}
        latents = {
            str(sc["var"]): [sc[k] for k in ("mean_ast", "sd_ast", "cov_ast", "corr_ast") if sc.get(k) is not None] for sc in self.l1_cont
        }
        rows = torch.arange(N, device=self.device)

        def reads(asts: List[Any], env: Dict[str, torch.Tensor], K: int, context: str, plate: Optional[str]) -> torch.Tensor:
            out = torch.zeros((q, N, 1 if by_unit else K), dtype=torch.bool, device=self.device)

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
                        term = torch.arange(k, device=self.device) * (not by_unit)
                        hit = torch.zeros((q + 1, n, 1 if by_unit else k), dtype=torch.bool, device=self.device)
                        hit[at, rows.view(-1, 1, 1), term.view(1, -1, 1)] = True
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
        out = torch.cat(out, dim=2)
        return out.any(dim=2, keepdim=True) if by_unit else out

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
            if sets is None or not prior_facts(blk["dist"])[1]:
                together(own)
            elif sets.shape[1] > 1:
                for row in np.unique(sets.cpu().numpy(), axis=0):
                    together(row[row >= 0])
        for x in self.prior_factors:
            together(np.concatenate([np.arange(0), *(at[n] for n in sorted(ast_names(x)) if n in at)]))
        return link

    def _unpack_env(
        self, u_t: torch.Tensor, h_t: torch.Tensor, jacobian: Optional[bool] = None
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """The parameters on their own scale, log p(u | h) and log p(h). Without `jacobian`, as densities on that scale:
        a distribution of the parameters needs it, one point does not (it is then the mode on their own scale)."""
        jacobian = self.jacobian if jacobian is None else jacobian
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
            lp_h = lp_h + log_prior_block(nat, lj if jacobian else 0.0 * lj, blk["dist"], p_args, aux_chol=aux_chol, free_nat=free_nat)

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
            lp_u = lp_u + log_prior_block(nat, lj if jacobian else 0.0 * lj, blk["dist"], p_args, aux_chol=aux_chol, free_nat=free_nat)
        for factor in self.prior_factors:
            lp_u = lp_u + eval_ast(factor, param_env, context="param", device=self.device)

        return param_env, lp_u, lp_h

    def natural_jacobian(self, x: np.ndarray) -> np.ndarray:
        """The derivative of `_natural()` in x = (u, h)."""
        x_t = torch.tensor(x, dtype=torch.float64, device=self.device)
        return torch.func.jacrev(lambda v: self._natural(v[: self.q_u], v[self.q_u :]))(x_t).cpu().numpy()

    def at_point(self, res: "FitResult", x: np.ndarray, P: np.ndarray) -> "FitResult":
        """One point: the estimates are those of x itself, and their covariance comes from its precision P by the delta method."""
        res.estimate = self._to_natural_batch(x[None, : self.q_u], x[None, self.q_u :])[0]
        J = self.natural_jacobian(x)
        res.vcov = J @ np.linalg.solve(P, J.T)
        res.sd = np.sqrt(np.maximum(np.diag(res.vcov), 0.0))
        return res

    def _natural(self, u_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        """The parameters on their own scale, in the order of `par_names`; an array column by column, as in R."""
        env, out = dict(self.raw_tensors), []
        for x, slices in ((h_t, self.h_slices), (u_t, self.u_slices)):
            for blk, a, b, shp in slices:
                p_args = [eval_ast(v, env, context="param", device=self.device) for v in blk["arg_asts"]] if blk["bijector"] == "interval" else []
                env[blk["var"]] = nat = biject_block(x[a:b], blk, shp, p_args)[0]
                out.append(nat.permute(tuple(range(nat.ndim - 1, -1, -1))).reshape(-1))
        return torch.cat(out) if out else u_t.new_zeros(0)

    def _to_natural_batch(self, draws_u: np.ndarray, draws_h: np.ndarray) -> np.ndarray:
        """`_natural()` of each draw."""
        u, h = (torch.as_tensor(np.array(v), dtype=torch.float64, device=self.device) for v in (draws_u, draws_h))
        with torch.no_grad():
            return torch.func.vmap(self._natural)(u, h).cpu().numpy()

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
        lp_c = torch.log(torch.clamp(pi_t[..., c_idx], min=1e-15)) - torch.log(pi_t.sum(dim=-1))  # p is divided by its sum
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
        packs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[torch.Tensor]:
        """Terms of log p(y_i, class | z_i), each [B, Q, K]: one per response, and the class probability.

        With the `packs` of `SharedNodes`: one per cell, for B = 1.
        """
        B, Q = z_theta.shape[0], z_theta.shape[1]
        l1_tensors = self._build_l1_cont_tensors(z_theta, param_env, unit_idx=unit_idx, disc_state=disc_state)
        out: List[torch.Tensor] = []

        if disc_spec is not None and disc_c_idx is not None:
            lp_c = self._eval_disc_logp_for_state(disc_spec, disc_c_idx, disc_A_t, param_env, l1_tensors, B)
            if unit_idx is not None and lp_c.ndim > 0 and lp_c.shape[0] == self.n_units:
                lp_c = lp_c[unit_idx]
            out.append(lp_c.expand(B, Q).unsqueeze(2))

        for ov in self.outcomes:
            pk = (packs or self.outcome_packs)[ov["name"]]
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

    def _classes(self) -> List[Dict[str, Any]]:
        """Arguments of `_unit_elements()` for each class; one empty set without classes."""
        if not self.l1_disc:
            return [{}]
        spec_d = self.l1_disc[0]
        states, A_t = self._disc_states_list(spec_d)
        return [
            dict(disc_state={spec_d["var"]: c_val}, disc_spec=spec_d, disc_c_idx=c, disc_A_t=A_t) for c, c_val in enumerate(states)
        ]

    def _own_nodes(
        self, env_det: Dict[str, torch.Tensor], z_cache: Any = None, newton_steps: int = 6, unit_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[List[Tuple[torch.Tensor, Dict[str, Any]]], torch.Tensor, Any]:
        """Nodes of its own for each unit, around its posterior mode: ([(z [B, Q, d], class)], log weights [B, S], modes)."""
        if self.d_theta > 0 and self.Z_t is None:
            raise RuntimeError(f"theta = 'exact' integrates at most 3 latent dimensions of a unit (got {self.d_theta}); use theta = 'normal'.")
        grids, log_w, modes = [], [], []
        for c, kw in enumerate(self._classes()):
            if self.d_theta == 0:
                B = self.n_units if unit_idx is None else len(unit_idx)
                z, lw, z_hat = torch.zeros((B, 1, 0), device=self.device), torch.zeros((B, 1), device=self.device), None
            else:
                z0 = z_cache[c] if isinstance(z_cache, list) else z_cache
                z0 = z0[unit_idx] if z0 is not None and unit_idx is not None else z0
                z_hat, S_z = self._solve_unit_modes(env_det, z_init=z0, newton_steps=newton_steps, unit_idx=unit_idx, **kw)
                eps, lw = (x if x is None or x.shape[0] != self.n_units or unit_idx is None or self.sampled == 0 else x[unit_idx] for x in (self.Z_t, self.lw_adj_t))
                z = z_hat.unsqueeze(1) + torch.einsum("nij,nqj->nqi" if self.sampled else "nij,qj->nqi", S_z, eps)
                lw = lw + torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1, keepdim=True)
            grids.append((z, kw))
            log_w.append(lw)
            modes.append(z_hat)
        return grids, torch.cat(log_w, dim=1), modes if self.l1_disc else modes[0]

    def _unit_log_terms(
        self, env: Dict[str, torch.Tensor], grids: List[Tuple[torch.Tensor, Dict[str, Any]]], log_w: torch.Tensor,
        unit_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """log of weight x p(y_i, node), [B, S]; its logsumexp is log p(y_i)."""
        return torch.cat([self._unit_log_joint_cont(z, env, unit_idx=unit_idx, **kw) for z, kw in grids], dim=1) + log_w

    def _shared_nodes(self, env_det: Dict[str, torch.Tensor]) -> Optional[SharedNodes]:
        """The nodes that all units share, or None when each unit has its own (see `shared_nodes.py`)."""
        if self._shared is not None and self.d_theta > 0 and not np.isfinite(self._shared.spacing):
            self._refine(env_det)
        return self._shared

    @cached_property
    def _shared(self) -> Optional[SharedNodes]:
        nodes = SharedNodes.build(self) if self.d_theta <= 3 and not self.sampled else None
        return nodes if nodes is None or self.d_theta > 0 or nodes.cheaper(1.0) else None

    def _refine(self, env_det: Dict[str, torch.Tensor]) -> bool:
        """Place the shared nodes closer when they are too far apart for the narrowest posterior. True when they changed."""
        nodes = self._shared
        if nodes is None or self.d_theta == 0:
            return False
        seen, sd = self.has_obs_unit, 1.0
        for kw in self._classes():
            S_z = self._solve_unit_modes(env_det, newton_steps=12, **kw)[1][seen]
            sd = min(sd, float(torch.linalg.matrix_norm(torch.linalg.inv(S_z), ord=2).max()) ** -1)
        spacing = 2.0 * POSTERIOR_REACH / self.n_points * sd
        if nodes.spacing <= 1.25 * spacing:
            return False
        if nodes.cheaper(spacing):
            nodes._place(spacing)
        else:
            self._shared = None
        return True

    def refine_nodes(self, u: np.ndarray, h: np.ndarray) -> bool:
        with torch.no_grad():
            env, _, _ = self._unpack_env(torch.as_tensor(u, device=self.device), torch.as_tensor(h, device=self.device))
        return self._refine(env)

    def eval_neg_log_post(
        self,
        u: np.ndarray,
        h: np.ndarray,
        z_cache: Any = None,
        need_grad: bool = True,
        newton_steps: int = 6,
    ) -> Tuple[float, np.ndarray, np.ndarray, Any]:
        """(-log p(y, u, h) with Layer 1 integrated out, its gradient in u and in h, the modes of the units)."""
        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.q_u > 0)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.dim_h > 0)
        env, lp_u, lp_h = self._unpack_env(u_t, h_t)
        targets = [x for x in (u_t, h_t) if x.requires_grad]
        total, grads = 0.0, [torch.zeros_like(x) for x in targets]

        def add(value: float, piece: torch.Tensor) -> None:
            """`piece` has the gradient of the part of the loss that `value` is."""
            nonlocal total
            total += value
            if targets and piece.requires_grad:
                for acc, g in zip(grads, torch.autograd.grad(piece, targets, retain_graph=True, allow_unused=True)):
                    if g is not None:
                        acc += g

        prior = -(lp_u + lp_h)
        add(float(prior.detach()), prior)
        env_det = {k: v.detach() for k, v in env.items()}
        latent = self.d_theta > 0 or self.C_classes > 1
        nodes = self._shared_nodes(env_det) if latent else None
        if nodes is not None:
            T = nodes.table(env, [(nodes.z, kw) for kw in self._classes()])
            ll, counts = nodes.expected_counts(T.detach())
            add(-ll, -(counts * T).sum())
        elif latent:
            modes = []
            for idx in self._unit_chunks():
                grids, log_w, z_hat = self._own_nodes(env_det, z_cache, newton_steps, idx)
                nll = -torch.logsumexp(self._unit_log_terms(env, grids, log_w, idx), dim=1)
                nll = nll[self.has_obs_unit if idx is None else self.has_obs_unit[idx]].sum()
                add(float(nll.detach()), nll)
                modes.append(z_hat)
            if self.d_theta > 0:
                z_cache = [torch.cat(m) for m in zip(*modes)] if self.l1_disc else torch.cat(modes)
        else:
            nll = -self._eval_unit_mll_vector(u_t, h_t, {}).sum()
            add(float(nll.detach()), nll)
        out = [g.cpu().numpy() for g in grads]
        gu = out.pop(0) if u_t.requires_grad else np.zeros(self.q_u)
        gh = out.pop(0) if h_t.requires_grad else np.zeros(self.dim_h)
        return total, gu, gh, z_cache

    def _unit_chunks(self) -> List[Optional[torch.Tensor]]:
        """Units to evaluate together, so that three dimensions or many units stay within the memory; [None] is all of them."""
        size = max(1, (self.sampled or (len(self.Z_t) if self.d_theta > 0 and self.Z_t is not None else 1)) * self._max_r_ov)
        if self.d_theta == 0 or self.n_units <= 64 or self.n_units * size <= 1_500_000:
            return [None]
        return list(torch.arange(self.n_units, device=self.device).split(max(32, 1_500_000 // size)))

    def _unit_posterior(
        self, u: np.ndarray, h: np.ndarray, z_cache: Any = None, own: bool = False,
    ) -> Tuple[List[Tuple[torch.Tensor, Dict[str, Any]]], torch.Tensor, bool]:
        """([(nodes z, class)], p(node | y_i) [N, S], shared): shared nodes are [1, Q, d]. `own`: nodes of its own for each unit."""
        with torch.no_grad():
            env, _, _ = self._unpack_env(torch.as_tensor(u, device=self.device), torch.as_tensor(h, device=self.device))
        nodes = None if own else self._shared_nodes(env)
        if nodes is not None:
            grids = [(nodes.z, kw) for kw in self._classes()]
            with torch.no_grad():
                T = nodes.table(env, grids)
                return grids, torch.cat([nodes.posterior(T, W)[1] for _, W in nodes.parts]), True
        grids, log_w, _ = self._own_nodes(env, z_cache, 8 if z_cache is None else 4)
        with torch.no_grad():
            return grids, torch.softmax(self._unit_log_terms(env, grids, log_w), dim=1), False

    def node_quality(self, u: np.ndarray, h: np.ndarray, z_cache: Any) -> Dict[str, Any]:
        """For nodes of `sample_nodes()`: how many of the K count after weighting, for the worst unit and for the median one."""
        if not self.sampled:
            return {}
        r = self._unit_posterior(u, h, z_cache, own=True)[1][self.has_obs_unit]
        ess = 1.0 / (r ** 2).sum(dim=1)
        return {"K": self.sampled, "ess_min": float(ess.min()), "ess_median": float(ess.median())}

    def _compute_unit_scores(
        self, u_np: np.ndarray, h_np: np.ndarray, z_cache: Any
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Posterior mean and sd of the continuous latent variables of each unit."""
        if self.d_theta <= 0 or self.Z_t is None:
            return None, None
        grids, r, _ = self._unit_posterior(u_np, h_np, z_cache)
        with torch.no_grad():
            env, _, _ = self._unpack_env(torch.as_tensor(u_np, device=self.device), torch.as_tensor(h_np, device=self.device))
            nat = [self._build_l1_cont_tensors(z, env, disc_state=kw.get("disc_state")) for z, kw in grids]
            theta = torch.cat([torch.cat([t[sc["var"]] for sc in self.l1_cont], dim=2) for t in nat], dim=1)
            mean = torch.stack([(r * theta[:, :, k]).sum(dim=1) for k in range(theta.shape[2])], dim=1)
            var = torch.stack([(r * (theta[:, :, k] - mean[:, k : k + 1]) ** 2).sum(dim=1) for k in range(theta.shape[2])], dim=1)
        return mean.cpu().numpy(), torch.sqrt(var).cpu().numpy()

    def _layer1_grids(self, frozen: Dict[str, Any]) -> List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """(nodes z, weights [N, S], arguments of the class) for each class of a frozen Layer 1 posterior."""
        weights = frozen["r_post"].chunk(len(frozen["grids"]), dim=1)
        return [(z, r, kw) for (z, kw), r in zip(frozen["grids"], weights)]

    def marginal(self, u: np.ndarray, h: np.ndarray) -> Marginal:
        """-log p(y, u, h) with theta integrated out, with nodes that fit (u, h): the table of `Rows` when it covers the model."""
        with torch.no_grad():
            env, _, _ = self._unpack_env(torch.as_tensor(u, device=self.device), torch.as_tensor(h, device=self.device))
        nodes = self._shared_nodes(env) if self.d_theta > 0 or self.C_classes > 1 else None
        if nodes is not None:
            if nodes.rows is False:
                nodes.rows = Rows.build(self) or Units(self)
            return nodes.rows
        if self._units is None:
            self._units = Units(self)
        return self._units

    @cached_property
    def _units(self) -> Optional[Units]:
        return None

    def _hessian_u(self, u: np.ndarray, h: np.ndarray, z_cache: Any = None) -> np.ndarray:
        return self.marginal(u, h).curvature(np.concatenate([u, h]))[: self.q_u, : self.q_u]

    def _freeze_layer1_posterior(self, u: np.ndarray, h: np.ndarray, z_cache: Any = None, own: bool = False) -> Dict[str, Any]:
        """Nodes of Layer 1 and their posterior weights; units without responses have weight 0."""
        seen = self.has_obs_unit.to(torch.float64).unsqueeze(1)
        if self.d_theta == 0 and self.C_classes == 1:
            return {"grids": [], "r_post": seen, "shared": False}
        grids, r, shared = self._unit_posterior(u, h, z_cache, own)
        return {"grids": grids, "r_post": r * seen, "shared": shared}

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

            if self.d_theta > 0 or self.C_classes > 1:
                grids, log_w, _ = self._own_nodes(p_det, newton_steps=8)
                unit_mll = torch.logsumexp(self._unit_log_terms(param_env, grids, log_w), dim=1)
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
        variance `var_eta = diag(J Sigma_u J^T)` from the Cholesky factor.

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
        if st is None or "u_hat" not in st or "L" not in st:
            raise ValueError("predict_curve() requires a FitResult from method='cvb' with Laplace state.")

        u_hat = np.asarray(st["u_hat"], dtype=np.float64).reshape(-1)
        h_hat = np.asarray(st.get("h_hat", np.zeros(self.dim_h, dtype=np.float64)), dtype=np.float64).reshape(-1)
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
                jac = torch.func.jacrev if M <= q else torch.func.jacfwd
                J_2d = jac(lambda u_v: eta_of_u(u_v).reshape(-1))(u_t).detach().cpu().numpy()
                var_1d = np.sum(whiten_gradient(st["L"], J_2d.T) ** 2, axis=0)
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

    def check_nodes(self) -> None:
        """The nodes are held in the gradient, which is right only when the rule is accurate."""
        if self.d_theta > 0 and self.n_points < 3:
            raise ValueError(f"theta = 'exact' needs at least 3 quadrature points per latent dimension (got {self.n_points}); 7 or more is advised.")

    def _smart_init(self) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic well-conditioned unconstrained starting values (with class & factor symmetry breaking)."""
        u0 = np.zeros(self.q_u, dtype=np.float64)
        h0 = np.zeros(self.dim_h, dtype=np.float64)
        own_h = {str(blk["var"]) for blk in self.spec["layer3_h"]}
        for x, slices in ((u0, self.u_slices), (h0, self.h_slices)):
            for blk, a, b, shp in slices:
                if str(blk["var"]) not in own_h:
                    self._start_block(x, blk, a, b, shp)
                elif blk["bijector"] in ("log", "positive"):
                    x[a:b] = -0.3
        return u0, h0

    def better_signs(self, u: np.ndarray, h: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The loadings start positive, and one that is negative can stay behind 0. (u, h) with the loadings of a variable, or of one
        column of it, in the other sign, when the loss is lower there; None when it is not."""
        best, found = float(self.eval_neg_log_post(u, h, need_grad=False)[0]), None
        for k, slices in enumerate((self.u_slices, self.h_slices)):
            for blk, a, b, shp in slices:
                if str(blk["var"]) not in self.loading_vars or blk["bijector"] != "identity" or b == a:
                    continue
                n = shp[0] if len(shp) == 2 and b - a == shp[0] * shp[1] and shp[1] > 1 else b - a
                for i, j in {(a, b), *((c, c + n) for c in range(a, b, n))}:
                    x = [np.array(v) for v in (found or (u, h))]
                    x[k][i:j] *= -1.0
                    value = float(self.eval_neg_log_post(*x, need_grad=False)[0])
                    if value < best - 0.01:
                        best, found = value, (x[0], x[1])
        return found

    def _start_location(self, blk: Dict[str, Any]) -> float:
        """Where the prior is, when that is one known number; 0 otherwise."""
        loc = split_location(blk)[0]
        return (self._try_eval_scalar(loc) if loc is not None else None) or 0.0

    def _start_block(self, u0: np.ndarray, blk: Dict[str, Any], a: int, b: int, shp: Tuple[int, ...]) -> None:
        """Starting values of one variable, into x[a:b]."""
        d = b - a
        if d == 0:
            return
        ord_ax = blk.get("ordered_axis")
        if blk.get("init") is not None:
            u0[a:b] = blk["init"]
        elif ord_ax is not None:
            arr = np.full(shp, -0.2, dtype=np.float64)
            arr_t = np.moveaxis(arr, int(ord_ax) - 1, -1)
            arr_t[..., 0] = -0.8
            u0[a:b] = np.moveaxis(arr_t, -1, int(ord_ax) - 1).ravel(order="F")
        elif self.C_classes > 1 and len(shp) == 2 and (shp[1] == self.C_classes or shp[0] == self.C_classes) and blk.get("fix_vals") is None and blk["bijector"] != "simplex":
            if shp[1] == self.C_classes:
                spread = np.linspace(-0.75, 0.75, shp[1])[None, :] + np.linspace(-0.15, 0.15, shp[0])[:, None]
            else:
                spread = np.linspace(-0.75, 0.75, shp[0])[:, None] + np.linspace(-0.15, 0.15, shp[1])[None, :]
            u0[a:b] = spread.ravel(order="F")
        elif self.C_classes > 1 and len(shp) == 1 and shp[0] == self.C_classes and blk["bijector"] == "identity" and blk.get("fix_vals") is None:
            u0[a:b] = self._start_location(blk) + np.linspace(-0.6, 0.6, self.C_classes)
        elif blk["bijector"] in ("logit", "unit_interval"):
            a_p = self._try_eval_scalar(blk["arg_asts"][0]) if len(blk["arg_asts"]) >= 1 else None
            b_p = self._try_eval_scalar(blk["arg_asts"][1]) if len(blk["arg_asts"]) >= 2 else None
            if a_p is not None and b_p is not None and (a_p + b_p) > 0:
                m_p = float(np.clip(a_p / max(a_p + b_p, 1e-6), 0.05, 0.95))
                u0[a:b] = math.log(m_p / (1.0 - m_p))
            else:
                u0[a:b] = -1.2
        elif blk["bijector"] == "identity":
            mu_p = self._start_location(blk)
            if abs(mu_p) < 1e-8 and str(blk["var"]) in self.loading_vars:
                u0[a:b] = 0.5 + 0.1 * np.sin(np.arange(1, d + 1, dtype=np.float64))
            else:
                u0[a:b] = mu_p

    def fit(self, method: str = "variational", compile: Any = "auto", **kwargs: Any) -> FitResult:
        """Run a solver of the registry; `kwargs` are its own arguments, and one it does not know is an error."""
        if method not in SOLVER_REGISTRY:
            raise ValueError(f"Unknown solver '{method}'. Registered solvers: {sorted(SOLVER_REGISTRY)}.")
        solver = SOLVER_REGISTRY[method]
        known = inspect.signature(solver).parameters
        for k in kwargs:
            if k in RENAMED_ARGUMENTS and k not in known:
                raise TypeError(f"{method}(): `{k}` is now `{RENAMED_ARGUMENTS[k]}`.")
            if k not in known and all(p.kind != inspect.Parameter.VAR_KEYWORD for p in known.values()):
                raise TypeError(f"{method}(): unknown argument `{k}`; it has {', '.join(list(known)[1:])}.")
        n_obs = sum(int(ov.get("n_obs", 0)) for ov in self.outcomes)
        self.use_compile = resolve_compile_flag(compile, n_obs=n_obs, device=self.device)
        with compiled_kernels(self.use_compile):
            res = solver(copy.copy(self), **kwargs)  # a solver may set `jacobian`
        res.diagnostics.update(torch_version=str(torch.__version__), torch_compile=self.use_compile)
        return res


# examples/plugins/ shows how to add solvers of your own
from .solvers_cvb import solve_cvb  # noqa: E402,F401
from .solvers_mml import solve_mml  # noqa: E402,F401
from .solvers_vi import solve_amvi, solve_gvaq, solve_iwvi  # noqa: E402,F401

register_solver("iwvi")(solve_iwvi)
from .variational import solve_variational  # noqa: E402,F401
