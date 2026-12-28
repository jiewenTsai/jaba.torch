"""
EGM-Hardened Generic 3-Layer GLLVAM PyTorch Engine (`jaba_py` v1.0.0).

Compiles ANY certified jaba.ir JSON Schema v1.0 spec into an exact PyTorch float64 solver
with ZERO hardcoded model equations:
  - `cvb`  : Primary 3-layer Collapsed Variational / Quadrature-Laplace Bayes (AGHQ/discrete L1,
             Distance-2 colored sparse Hessian + RCM Cholesky L2, AGHQ / Vehtari PSIS + Alg 1 L3)
  - `gva`  : Reparameterized Monte Carlo Gaussian Variational Approximation (scales to high d_theta > 3)
  - `iwvi` : Importance-Weighted Variational Inference / IWAE (scales to high d_theta > 3, minibatchable)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg, optimize

from .ast_eval import eval_ast
from .sparse_hess import eval_colored_hessian, greedy_distance2_coloring, rcm_cholesky, sample_from_rcm_cholesky

torch.set_default_dtype(torch.float64)

_LOG_2PI = math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def resolve_device(device: str = "cpu") -> torch.device:
    dev = str(device or "cpu").lower()
    if dev == "auto":
        # Never route float64 workloads to Apple MPS (MPS does not support float64)
        return torch.device("cpu")
    if dev == "mps":
        raise ValueError("jaba_py requires float64 precision, which Apple MPS does not support; use device = 'cpu' or 'cuda'.")
    if dev == "cuda" and not torch.cuda.is_available():
        raise ValueError("device = 'cuda' requested but CUDA is not available in this Python environment.")
    return torch.device(dev)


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


def gh_rule_standard_normal(n: int) -> Tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite.hermgauss(n)
    z = math.sqrt(2.0) * x
    log_w = np.log(w / math.sqrt(math.pi))
    return z.astype(np.float64), log_w.astype(np.float64)


def gh_grid_nd(d: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    z1, lw1 = gh_rule_standard_normal(n)
    if d == 1:
        return z1[:, None], lw1
    mesh = np.meshgrid(*([z1] * d), indexing="ij")
    Z = np.stack([m.ravel() for m in mesh], axis=-1)
    wmesh = np.meshgrid(*([lw1] * d), indexing="ij")
    log_w = np.sum(np.stack([m.ravel() for m in wmesh], axis=-1), axis=-1)
    return Z, log_w


def _gpd_pareto_k(tail_vals: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Zhang & Stephens (2009) empirical-Bayes GPD fit for Vehtari et al. (2024) PSIS.
    Convention: b = -k_vehtari / sigma, so for heavy tails (k_vehtari > 0), b < 0,
    1 - b*x > 1, and k_raw = +mean(log(1 - b*x)) > 0, sigma = -k_raw / b > 0.
    """
    x = np.sort(np.asarray(tail_vals, dtype=np.float64))
    n = len(x)
    if n < 5 or x[-1] <= 0.0:
        return 0.0, x
    m = 20 + int(math.floor(math.sqrt(n)))
    q25 = x[max(0, int(math.floor(n / 4.0 + 0.5)) - 1)]
    if q25 <= 0.0:
        q25 = max(x[-1] * 1e-6, 1e-12)
    b_grid = 1.0 / x[-1] + (1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / (3.0 * q25)
    log_prof = np.empty(m, dtype=np.float64)
    for idx, b in enumerate(b_grid):
        arg = 1.0 - b * x
        if np.any(arg <= 0.0):
            log_prof[idx] = -np.inf
        else:
            k_b = -np.mean(np.log(arg))  # k_b = -k_vehtari; b/k_b = +1/sigma > 0
            if abs(k_b) < 1e-12 or (b / k_b) <= 0.0:
                log_prof[idx] = -np.inf
            else:
                log_prof[idx] = n * (np.log(b / k_b) + k_b - 1.0)
    mx = float(np.max(log_prof))
    if not np.isfinite(mx):
        return 0.0, x
    w_b = np.exp(log_prof - mx)
    w_b /= np.sum(w_b)
    b_hat = float(np.sum(b_grid * w_b))
    # Positive sign: k_raw > 0 for heavy right tails (b_hat < 0), k_raw < 0 for bounded tails (b_hat > 0)
    k_raw = float(np.mean(np.log(np.maximum(1.0 - b_hat * x, 1e-300))))
    # Weakly informative shrinkage toward 0.5 (Vehtari et al. 2024 Eq. 12)
    k_hat = (n * k_raw + 10.0 * 0.5) / (n + 10.0)
    sigma = -k_raw / b_hat if abs(b_hat) > 1e-15 else float(np.mean(x))
    if not np.isfinite(sigma) or sigma <= 0.0:
        return float(k_hat), x
    p_grid = (np.arange(1, n + 1) - 0.5) / n
    if abs(k_hat) > 1e-8:
        q_smooth = (sigma / k_hat) * (np.power(1.0 - p_grid, -k_hat) - 1.0)
    else:
        q_smooth = -sigma * np.log(1.0 - p_grid)
    q_smooth = np.clip(q_smooth, 0.0, x[-1])
    return float(k_hat), q_smooth


def psis_smooth_log_weights(log_w: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Apply Pareto Smoothed Importance Sampling to unnormalized log importance ratios."""
    lw = np.asarray(log_w, dtype=np.float64)
    M = len(lw)
    mx = float(np.max(lw))
    lw_shift = lw - mx
    S_tail = min(int(math.ceil(min(0.2 * M, 3.0 * math.sqrt(M)))), M - 1)
    if S_tail < 5:
        log_z = mx + float(np.log(np.mean(np.exp(lw_shift))))
        w = np.exp(lw_shift - np.log(np.sum(np.exp(lw_shift))))
        return w, 0.0, log_z

    order = np.argsort(lw_shift)
    cutoff_idx = M - S_tail - 1
    u_cut = float(lw_shift[order[cutoff_idx]])
    tail_pos = order[M - S_tail :]
    tail_excess = np.exp(lw_shift[tail_pos]) - math.exp(u_cut)
    k_hat, smooth_excess = _gpd_pareto_k(tail_excess)

    lw_out = lw_shift.copy()
    if np.all(np.isfinite(smooth_excess)):
        lw_out[tail_pos] = np.log(np.maximum(math.exp(u_cut) + smooth_excess, 1e-300))
    mx2 = float(np.max(lw_out))
    w_unnorm = np.exp(lw_out - mx2)
    w_sum = float(np.sum(w_unnorm))
    log_z = mx + mx2 + math.log(w_sum / M)
    return w_unnorm / w_sum, k_hat, log_z


def _biject_forward(unc: torch.Tensor, bij: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if bij == "identity":
        return unc, torch.tensor(0.0, dtype=torch.float64, device=unc.device)
    if bij == "log":
        return torch.exp(unc), unc.sum()
    if bij == "logit":
        return torch.sigmoid(unc), (-F.softplus(-unc) - F.softplus(unc)).sum()
    if bij == "simplex":
        z = torch.cat([unc, torch.zeros(1, dtype=torch.float64, device=unc.device)])
        log_pi = F.log_softmax(z, dim=0)
        return torch.exp(log_pi), log_pi.sum()
    raise ValueError(f"Unsupported bijector: {bij}")


def _reshape_fortran(flat_1d: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
    if len(shape) == 1:
        return flat_1d.reshape(()) if shape[0] == 1 else flat_1d
    rev = tuple(reversed(shape))
    return flat_1d.reshape(rev).permute(*reversed(range(len(shape))))


def _log_prior_block(nat: torch.Tensor, log_jac: torch.Tensor, dist: str, args: List[torch.Tensor]) -> torch.Tensor:
    dev = nat.device
    if dist == "normal":
        mu = args[0] if len(args) >= 1 else torch.tensor(0.0, device=dev)
        sd = args[1] if len(args) >= 2 else torch.tensor(1.0, device=dev)
        lp = -0.5 * ((nat - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
        return lp.sum() + log_jac
    if dist == "lognormal":
        mu = args[0] if len(args) >= 1 else torch.tensor(0.0, device=dev)
        sd = args[1] if len(args) >= 2 else torch.tensor(1.0, device=dev)
        lx = torch.log(nat)
        lp = -0.5 * ((lx - mu) / sd) ** 2 - lx - torch.log(sd) - 0.5 * _LOG_2PI
        return lp.sum() + log_jac
    if dist == "half_normal":
        sd = args[0] if len(args) >= 1 else torch.tensor(1.0, device=dev)
        lp = math.log(2.0) - 0.5 * _LOG_2PI - torch.log(sd) - 0.5 * (nat / sd) ** 2
        return lp.sum() + log_jac
    if dist == "half_t":
        df = args[0] if len(args) >= 1 else torch.tensor(3.0, device=dev)
        sd = args[1] if len(args) >= 2 else torch.tensor(1.0, device=dev)
        lp = (
            math.log(2.0) + torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df)
            - 0.5 * torch.log(df * math.pi) - torch.log(sd)
            - 0.5 * (df + 1.0) * torch.log1p((nat / sd) ** 2 / df)
        )
        return lp.sum() + log_jac
    if dist == "gamma":
        shape = args[0] if len(args) >= 1 else torch.tensor(2.0, device=dev)
        rate = args[1] if len(args) >= 2 else torch.tensor(2.0, device=dev)
        lp = shape * torch.log(rate) - torch.lgamma(shape) + (shape - 1.0) * torch.log(nat) - rate * nat
        return lp.sum() + log_jac
    if dist == "exponential":
        rate = args[0] if len(args) >= 1 else torch.tensor(1.0, device=dev)
        return (torch.log(rate) - rate * nat).sum() + log_jac
    if dist == "beta":
        a = args[0] if len(args) >= 1 else torch.tensor(2.0, device=dev)
        b = args[1] if len(args) >= 2 else torch.tensor(2.0, device=dev)
        log_b = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        lp = (
            (a - 1.0) * torch.log(torch.clamp(nat, 1e-15, 1.0))
            + (b - 1.0) * torch.log(torch.clamp(1.0 - nat, 1e-15, 1.0))
            - log_b
        )
        return lp.sum() + log_jac
    if dist == "dirichlet":
        alpha = args[0]
        if alpha.ndim == 0:
            alpha = alpha.expand_as(nat)
        log_norm = torch.lgamma(alpha.sum()) - torch.lgamma(alpha).sum()
        lp = log_norm + ((alpha - 1.0) * torch.log(torch.clamp(nat, 1e-15, 1.0))).sum()
        return lp + log_jac
    if dist in ("student_t", "t"):
        df = args[0]
        mu = args[1] if len(args) >= 2 else torch.tensor(0.0, device=dev)
        sd = args[2] if len(args) >= 3 else torch.tensor(1.0, device=dev)
        lp = (
            torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df)
            - 0.5 * torch.log(df * math.pi) - torch.log(sd)
            - 0.5 * (df + 1.0) * torch.log1p(((nat - mu) / sd) ** 2 / df)
        )
        return lp.sum() + log_jac
    raise ValueError(f"Unsupported prior distribution: {dist}")


def _outcome_loglik_safe(
    y: torch.Tensor,
    eta: torch.Tensor,
    valid_mask: torch.Tensor,
    dist: str,
    link: str,
    extra: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Numerically stable elementwise log-likelihood with pre-likelihood NaN/Inf sanitization
    so masked-out NA observations NEVER trigger PyTorch's 0.0 * NaN backward-pass trap.
    """
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))

    if dist == "bernoulli":
        if link == "logit":
            ll = y_s * eta_s - F.softplus(eta_s)
        elif link == "probit":
            # Exact log-space probit (never loses gradients in tails)
            ll = y_s * torch.special.log_ndtr(eta_s) + (1.0 - y_s) * torch.special.log_ndtr(-eta_s)
        elif link == "cloglog":
            ec = torch.exp(torch.clamp(eta_s, -30.0, 20.0))
            log_p1 = torch.log(torch.clamp(-torch.expm1(-ec), min=1e-300))
            log_p0 = -ec
            ll = y_s * log_p1 + (1.0 - y_s) * log_p0
        else:
            p = torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
            ll = y_s * torch.log(p) + (1.0 - y_s) * torch.log1p(-p)
    elif dist == "bernoulli_3pl":
        g_raw = extra["g"]
        g_s = torch.clamp(torch.where(valid_mask, g_raw, torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
        # Log-space 3PL: log(g + (1-g)*sigmoid(eta)) and log((1-g)*sigmoid(-eta))
        log_1mg = torch.log1p(-g_s)
        log_p1 = torch.logaddexp(torch.log(g_s), log_1mg - F.softplus(-eta_s))
        log_p0 = log_1mg - F.softplus(eta_s)
        ll = y_s * log_p1 + (1.0 - y_s) * log_p0
    elif dist == "normal":
        sd_raw = extra["sd"]
        sd_s = torch.clamp(torch.where(valid_mask, sd_raw, torch.ones_like(eta_s)), min=1e-12)
        ll = -0.5 * ((y_s - eta_s) / sd_s) ** 2 - torch.log(sd_s) - 0.5 * _LOG_2PI
    elif dist == "poisson":
        log_lam = eta_s if link == "log" else torch.log(torch.clamp(eta_s, min=1e-12))
        ll = y_s * log_lam - torch.exp(torch.clamp(log_lam, max=30.0)) - torch.lgamma(y_s + 1.0)
    else:
        raise ValueError(f"Unsupported outcome distribution: {dist} ({link})")

    return ll * valid_mask.to(torch.float64)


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


class GLLVAMPyTorchEngine:
    """Generic 3-layer GLLVAM engine built strictly from jaba.ir JSON Schema v1.0 spec."""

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

        if self.d_theta > 0 and self.C_classes > 1:
            raise NotImplementedError(
                "Hybrid continuous + discrete Layer 1 models are not yet supported in jaba.torch v1.0.0; "
                "use jaba::gibbs()."
            )

        self.outcomes = spec["outcomes"]
        self.l1_cont = spec["layer1_cont"]
        self.l1_disc = spec["layer1_disc"]
        self.l2_blocks = spec["layer2_u"]
        self.l3_blocks = spec["layer3_h"]

        if len(self.l1_disc) > 1:
            raise NotImplementedError(
                "Joint multi-variable discrete Layer 1 models are not yet supported in jaba.torch v1.0.0; "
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

        # Natural parameter names in R column-major order (matching jaba.ir)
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
                # Column-major R indices: v[i, j, ...]
                for flat_idx in range(d_nat):
                    coords = np.unravel_index(flat_idx, shp, order="F")
                    coord_str = ",".join(str(c + 1) for c in coords)
                    self.par_names.append(f"{v}[{coord_str}]")

        # Structural metadata from spec.json (no name-based heuristics!)
        manifest = spec.get("data_manifest", {}) or {}
        index_cols = set(spec.get("index_cols", []) or [])
        obs_cols = set(spec.get("obs_cols", []) or [])

        self.raw_tensors: Dict[str, torch.Tensor] = {}
        for k, arr in raw_data.items():
            dt = torch.long if np.issubdtype(arr.dtype, np.integer) else torch.float64
            t = torch.as_tensor(arr, dtype=dt, device=self.device)
            is_sc = bool(manifest.get(k, {}).get("is_scalar", False))
            if is_sc and t.ndim == 1 and t.numel() == 1:
                t = t.reshape(())
            self.raw_tensors[k] = t

        # Pack ragged/regular unit observations into [N, 1, R_max] (and 2D obs matrices into [N, 1, R_max, K])
        self.obs_env_base: Dict[str, torch.Tensor] = dict(self.raw_tensors)
        if isinstance(self.primary_plate, str) and self.primary_plate in raw_data:
            p_col = np.asarray(raw_data[self.primary_plate], dtype=np.int64) - 1
            if p_col.size > 0 and (int(p_col.min()) < 0 or int(p_col.max()) >= self.n_units):
                raise IndexError(
                    f"primary_plate '{self.primary_plate}' has out-of-range indices "
                    f"[{int(p_col.min()) + 1}, {int(p_col.max()) + 1}] for n_units = {self.n_units}"
                )
            counts_u = np.bincount(p_col, minlength=self.n_units)
            r_max = max(1, int(np.max(counts_u))) if self.n_units > 0 else 1
            order = np.argsort(p_col, kind="mergesort")
            pos_in_unit = np.empty(self.n_obs, dtype=np.int64)
            starts = np.zeros(self.n_units + 1, dtype=np.int64)
            np.cumsum(counts_u, out=starts[1:])
            for u_i in range(self.n_units):
                c_i = counts_u[u_i]
                if c_i > 0:
                    pos_in_unit[starts[u_i] : starts[u_i + 1]] = np.arange(c_i)
            u_sorted = p_col[order]
            mask_np = np.zeros((self.n_units, r_max), dtype=np.float64)
            mask_np[u_sorted, pos_in_unit] = 1.0
            self.r_max = r_max
            self.unit_mask = torch.as_tensor(mask_np, dtype=torch.float64, device=self.device).unsqueeze(1)
            self.has_obs_unit = torch.as_tensor(counts_u > 0, dtype=torch.bool, device=self.device)

            for k, arr in raw_data.items():
                if k in obs_cols and arr.ndim == 1 and len(arr) == self.n_obs:
                    if k in index_cols or np.issubdtype(arr.dtype, np.integer):
                        # Pad unused ragged index slots with 1 (safe 0-based index 0)
                        pad = np.ones((self.n_units, r_max), dtype=np.int64)
                        pad[u_sorted, pos_in_unit] = arr[order]
                        self.obs_env_base[k] = torch.as_tensor(pad, dtype=torch.long, device=self.device).unsqueeze(1)
                    else:
                        pad = np.zeros((self.n_units, r_max), dtype=np.float64)
                        pad[u_sorted, pos_in_unit] = arr[order]
                        self.obs_env_base[k] = torch.as_tensor(pad, dtype=torch.float64, device=self.device).unsqueeze(1)
                elif arr.ndim == 2 and arr.shape[0] == self.n_obs and self.n_obs != self.n_units:
                    # 2D observation-level design matrix X [n_obs, K] -> [N, 1, R_max, K] for X %*% beta
                    K_col = arr.shape[1]
                    pad2 = np.zeros((self.n_units, r_max, K_col), dtype=np.float64)
                    pad2[u_sorted, pos_in_unit, :] = arr[order, :]
                    self.obs_env_base[k] = torch.as_tensor(pad2, dtype=torch.float64, device=self.device).unsqueeze(1)
        else:
            self.r_max = 1
            self.unit_mask = torch.ones((self.n_units, 1, 1), dtype=torch.float64, device=self.device)
            self.has_obs_unit = torch.ones(self.n_units, dtype=torch.bool, device=self.device)
            for k, arr in raw_data.items():
                if k in obs_cols and arr.ndim == 1 and len(arr) == self.n_obs:
                    dt = torch.long if (k in index_cols or np.issubdtype(arr.dtype, np.integer)) else torch.float64
                    self.obs_env_base[k] = torch.as_tensor(arr, dtype=dt, device=self.device).view(self.n_units, 1, 1)

        # Precompute per-outcome finite validity masks (prevents NA/NaN backward-pass poison!)
        self.outcome_masks: Dict[str, torch.Tensor] = {}
        for ov in self.outcomes:
            y_t = self.obs_env_base[ov["name"]]
            self.outcome_masks[ov["name"]] = (self.unit_mask > 0.5) & torch.isfinite(y_t.to(torch.float64))

        # Quadrature grid for d_theta in 1..3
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
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        param_env = dict(self.raw_tensors)
        obs_env = dict(self.obs_env_base)

        l3_nat_jac: List[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]] = []
        for blk, a, b, shp in self.h_slices:
            sl = h_t[a:b]
            nat_1d, lj = _biject_forward(sl, blk["bijector"])
            nat = _reshape_fortran(nat_1d, shp)
            param_env[blk["var"]] = nat
            obs_env[blk["var"]] = nat
            l3_nat_jac.append((blk, nat, lj))

        l2_nat_jac: List[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]] = []
        for blk, a, b, shp in self.u_slices:
            sl = u_t[a:b]
            nat_1d, lj = _biject_forward(sl, blk["bijector"])
            nat = _reshape_fortran(nat_1d, shp)
            param_env[blk["var"]] = nat
            obs_env[blk["var"]] = nat
            l2_nat_jac.append((blk, nat, lj))

        lp_h = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        for blk, nat, lj in l3_nat_jac:
            p_args = [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
            lp_h = lp_h + _log_prior_block(nat, lj, blk["dist"], p_args)

        lp_u = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        for blk, nat, lj in l2_nat_jac:
            p_args = [eval_ast(ast_a, param_env, context="param", device=self.device) for ast_a in blk["arg_asts"]]
            lp_u = lp_u + _log_prior_block(nat, lj, blk["dist"], p_args)

        return param_env, obs_env, lp_u, lp_h

    def _to_natural_batch(self, draws_u: np.ndarray, draws_h: np.ndarray) -> np.ndarray:
        """Vectorized NumPy map [S, q_u] x [S, dim_h] -> [S, P_nat] in R column-major order."""
        S = draws_u.shape[0]
        chunks: List[np.ndarray] = []

        def _bij_np(mat: np.ndarray, bij: str) -> np.ndarray:
            if bij == "identity":
                return mat
            if bij == "log":
                return np.exp(mat)
            if bij == "logit":
                return 1.0 / (1.0 + np.exp(-np.clip(mat, -500.0, 500.0)))
            if bij == "simplex":
                z = np.concatenate([mat, np.zeros((mat.shape[0], 1), dtype=np.float64)], axis=1)
                z -= np.max(z, axis=1, keepdims=True)
                ez = np.exp(z)
                return ez / np.sum(ez, axis=1, keepdims=True)
            raise ValueError(f"Unsupported bijector: {bij}")

        for blk, a, b, _ in self.h_slices:
            chunks.append(_bij_np(draws_h[:, a:b], blk["bijector"]))
        for blk, a, b, _ in self.u_slices:
            chunks.append(_bij_np(draws_u[:, a:b], blk["bijector"]))
        return np.hstack(chunks) if chunks else np.zeros((S, 0), dtype=np.float64)

    def _unit_log_joint_cont(
        self,
        z_theta: torch.Tensor,
        param_env: Dict[str, torch.Tensor],
        obs_env: Dict[str, torch.Tensor],
        unit_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate unit-level log p(y_i, z_i | u, h) for z_theta [B, Q, d_theta] -> [B, Q]."""
        B = z_theta.shape[0]
        l1_tensors: Dict[str, torch.Tensor] = {}
        col_at = 0
        for spec_c in self.l1_cont:
            nc = int(spec_c.get("n_cols", 1))
            mu_k = eval_ast(spec_c["mean_ast"], param_env, context="unit", device=self.device)
            sd_k = eval_ast(spec_c["sd_ast"], param_env, context="unit", device=self.device)
            if mu_k.ndim == 1 and mu_k.shape[0] == self.n_units:
                if unit_idx is not None:
                    mu_k = mu_k[unit_idx]
                mu_k = mu_k.view(B, 1, 1)
            if sd_k.ndim == 1 and sd_k.shape[0] == self.n_units:
                if unit_idx is not None:
                    sd_k = sd_k[unit_idx]
                sd_k = sd_k.view(B, 1, 1)
            l1_tensors[spec_c["var"]] = mu_k + sd_k * z_theta[:, :, col_at : col_at + nc]
            col_at += nc

        if unit_idx is not None:
            sub_obs = {
                k: (v[unit_idx] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == self.n_units else v)
                for k, v in obs_env.items()
            }
        else:
            sub_obs = obs_env

        ll_total = torch.zeros((B, z_theta.shape[1]), dtype=torch.float64, device=self.device)
        for ov in self.outcomes:
            y_t = sub_obs[ov["name"]]
            vmask = self.outcome_masks[ov["name"]][unit_idx] if unit_idx is not None else self.outcome_masks[ov["name"]]
            eta_t = eval_ast(
                ov["eta_ast"], sub_obs, context="obs", plate_var=self.primary_plate,
                l1_tensors=l1_tensors, n_units=B, r_max=self.r_max, device=self.device,
            )
            extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
            extra_t = {
                ek: eval_ast(
                    east, sub_obs, context="obs", plate_var=self.primary_plate,
                    l1_tensors=l1_tensors, n_units=B, r_max=self.r_max, device=self.device,
                )
                for ek, east in extra_dict.items()
            }
            ll_elem = _outcome_loglik_safe(y_t, eta_t, vmask, ov["dist"], ov["link"], extra_t)
            ll_total = ll_total + ll_elem.sum(dim=2)

        lp_z = -0.5 * (z_theta**2).sum(dim=2) - 0.5 * self.d_theta * _LOG_2PI
        return ll_total + lp_z

    def _solve_unit_modes(
        self,
        param_env_det: Dict[str, torch.Tensor],
        obs_env_det: Dict[str, torch.Tensor],
        z_init: Optional[torch.Tensor] = None,
        newton_steps: int = 6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (
            torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=self.device)
            if z_init is None
            else z_init.detach().clone()
        )
        if self.d_theta == 1:
            for _ in range(newton_steps):
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint_cont(z_v.unsqueeze(1), param_env_det, obs_env_det).squeeze(1)
                g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
                h2 = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0]
                with torch.no_grad():
                    step = torch.clamp(g.detach() / torch.clamp(-h2, min=1e-4), -2.0, 2.0)
                    z = z + step
                    if step.abs().max().item() < 1e-7:
                        break
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint_cont(z_v.unsqueeze(1), param_env_det, obs_env_det).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h2 = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0]
            with torch.no_grad():
                S_z = torch.rsqrt(torch.clamp(-h2, min=1e-6)).unsqueeze(-1)
            return z.detach(), S_z.detach()

        # Eigenvalue-clamped damped Newton for d_theta >= 2 (safe even on non-log-concave 3PL)
        for _ in range(newton_steps):
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint_cont(z_v.unsqueeze(1), param_env_det, obs_env_det).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h_cols = [
                torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
                for k in range(self.d_theta)
            ]
            H = torch.stack(h_cols, dim=-1)
            with torch.no_grad():
                negH = -0.5 * (H + H.transpose(1, 2))
                evals, evecs = torch.linalg.eigh(negH)
                inv_e = 1.0 / torch.clamp(evals, min=1e-4)
                step = torch.einsum("nij,nj,nkj,nk->ni", evecs, inv_e, evecs, g.detach())
                step = torch.clamp(step, -2.0, 2.0)
                z = z + step
                if step.abs().max().item() < 1e-7:
                    break

        z_v = z.requires_grad_(True)
        lj = self._unit_log_joint_cont(z_v.unsqueeze(1), param_env_det, obs_env_det).squeeze(1)
        g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
        h_cols = [
            torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
            for k in range(self.d_theta)
        ]
        H = torch.stack(h_cols, dim=-1)
        with torch.no_grad():
            negH = -0.5 * (H + H.transpose(1, 2))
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
        z_cache: Optional[torch.Tensor] = None,
        need_grad: bool = True,
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        u_t = torch.as_tensor(u, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.q_u > 0)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=self.device).clone().requires_grad_(need_grad and self.dim_h > 0)

        param_env, obs_env, lp_u, lp_h = self._unpack_env(u_t, h_t)
        z_hat_out = z_cache

        if self.d_theta > 0:
            if self.Z_t is None:
                raise RuntimeError(f"cvb() quadrature Layer 1 requires d_theta <= 3 (got {self.d_theta}); use gva() or iwvi().")
            p_det = {k: v.detach() for k, v in param_env.items()}
            o_det = {k: v.detach() for k, v in obs_env.items()}
            z_hat, S_z = self._solve_unit_modes(p_det, o_det, z_init=z_cache)
            z_hat_out = z_hat
            log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
            z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
            lj_grid = self._unit_log_joint_cont(z_grid, param_env, obs_env)
            log_terms = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
            unit_mll = torch.logsumexp(log_terms, dim=1)
            total_ll = torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll)).sum()

        elif self.C_classes > 1:
            spec_d = self.l1_disc[0]
            if spec_d.get("dist") in ("bernoulli", "bern"):
                c_grid = torch.tensor([0, 1], dtype=torch.long, device=self.device).view(1, 2, 1)
                p_t = torch.clamp(eval_ast(spec_d["prob_ast"], param_env, context="param", device=self.device), 1e-15, 1.0 - 1e-15)
                log_pi = torch.stack([torch.log1p(-p_t), torch.log(p_t)])
            else:
                c_grid = torch.arange(1, self.C_classes + 1, dtype=torch.long, device=self.device).view(1, self.C_classes, 1)
                pi_t = eval_ast(spec_d["prob_ast"], param_env, context="param", device=self.device)
                log_pi = torch.log(torch.clamp(pi_t, min=1e-15))
            l1_tensors = {spec_d["var"]: c_grid}
            ll_mat = torch.zeros((self.n_units, self.C_classes), dtype=torch.float64, device=self.device)
            for ov in self.outcomes:
                y_t = obs_env[ov["name"]]
                vmask = self.outcome_masks[ov["name"]]
                eta_t = eval_ast(
                    ov["eta_ast"], obs_env, context="obs", plate_var=self.primary_plate,
                    l1_tensors=l1_tensors, n_units=self.n_units, r_max=self.r_max, device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, obs_env, context="obs", plate_var=self.primary_plate,
                        l1_tensors=l1_tensors, n_units=self.n_units, r_max=self.r_max, device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = _outcome_loglik_safe(y_t, eta_t, vmask, ov["dist"], ov["link"], extra_t)
                ll_mat = ll_mat + ll_elem.sum(dim=2)
            unit_mll = torch.logsumexp(ll_mat + log_pi.unsqueeze(0), dim=1)
            total_ll = torch.where(self.has_obs_unit, unit_mll, torch.zeros_like(unit_mll)).sum()

        else:
            total_ll = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            for ov in self.outcomes:
                y_t = obs_env[ov["name"]]
                vmask = self.outcome_masks[ov["name"]]
                eta_t = eval_ast(
                    ov["eta_ast"], obs_env, context="obs", plate_var=self.primary_plate,
                    l1_tensors=None, n_units=self.n_units, r_max=self.r_max, device=self.device,
                )
                extra_dict = ov["extra_asts"] if isinstance(ov.get("extra_asts"), dict) else {}
                extra_t = {
                    ek: eval_ast(
                        east, obs_env, context="obs", plate_var=self.primary_plate,
                        l1_tensors=None, n_units=self.n_units, r_max=self.r_max, device=self.device,
                    )
                    for ek, east in extra_dict.items()
                }
                ll_elem = _outcome_loglik_safe(y_t, eta_t, vmask, ov["dist"], ov["link"], extra_t)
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
        self, u_np: np.ndarray, h_np: np.ndarray, z_cache: Optional[torch.Tensor]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.d_theta <= 0 or self.Z_t is None:
            return None, None
        u_t = torch.as_tensor(u_np, dtype=torch.float64, device=self.device)
        h_t = torch.as_tensor(h_np, dtype=torch.float64, device=self.device)
        param_env, obs_env, _, _ = self._unpack_env(u_t, h_t)
        z_hat, S_z = self._solve_unit_modes(param_env, obs_env, z_init=z_cache)
        with torch.no_grad():
            log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
            z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, self.Z_t)
            lj_grid = self._unit_log_joint_cont(z_grid, param_env, obs_env)
            lw = lj_grid + self.lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
            w_post = torch.softmax(lw, dim=1)

            means, sds = [], []
            col_at = 0
            for spec_c in self.l1_cont:
                nc = int(spec_c.get("n_cols", 1))
                mu_k = eval_ast(spec_c["mean_ast"], param_env, context="unit", device=self.device)
                sd_k = eval_ast(spec_c["sd_ast"], param_env, context="unit", device=self.device)
                if mu_k.ndim == 1 and mu_k.shape[0] == self.n_units:
                    mu_k = mu_k.unsqueeze(1)
                if sd_k.ndim == 1 and sd_k.shape[0] == self.n_units:
                    sd_k = sd_k.unsqueeze(1)
                for cc in range(nc):
                    th_k = mu_k + sd_k * z_grid[:, :, col_at + cc]
                    eap = (w_post * th_k).sum(dim=1)
                    var = (w_post * (th_k - eap.unsqueeze(1)) ** 2).sum(dim=1).clamp(min=0.0)
                    means.append(eap.cpu().numpy())
                    sds.append(torch.sqrt(var).cpu().numpy())
                col_at += nc
            return np.column_stack(means), np.column_stack(sds)

    def _hessian_u(self, u: np.ndarray, h: np.ndarray, z_cache: Optional[torch.Tensor]) -> np.ndarray:
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64)
        _, g0, _, _ = self.eval_neg_log_post(u, h, z_cache=z_cache, need_grad=True)

        def grad_u(u_vec: np.ndarray) -> np.ndarray:
            _, gu, _, _ = self.eval_neg_log_post(u_vec, h, z_cache=z_cache, need_grad=True)
            return gu

        return eval_colored_hessian(grad_u, u, self.hess_rows, self.hess_cols, self.color_groups, g0=g0)

    def _smart_init(self) -> Tuple[np.ndarray, np.ndarray]:
        u0 = np.zeros(self.q_u, dtype=np.float64)
        for blk, a, b, _ in self.u_slices:
            if blk["bijector"] == "logit":
                u0[a:b] = -1.2
        h0 = np.zeros(self.dim_h, dtype=np.float64)
        for blk, a, b, _ in self.h_slices:
            if blk["bijector"] == "log":
                h0[a:b] = -0.5
        return u0, h0

    def fit(self, method: str = "cvb", **kwargs: Any) -> FitResult:
        if method == "cvb":
            return self.fit_cvb(**kwargs)
        if method in ("gva", "iwvi"):
            return self.fit_vi(method=method, **kwargs)
        raise ValueError(f"Unknown method '{method}'. Supported in jaba.torch v1.0.0: 'cvb', 'gva', 'iwvi'.")

    def fit_cvb(
        self,
        outer_method: str = "auto",
        outer_gh: int = 5,
        S_draws: int = 1000,
        M_psis: int = 800,
        k_stop: float = 0.7,
        seed: int = 1,
        **_: Any,
    ) -> FitResult:
        t0 = time.perf_counter()
        S_draws = max(2, int(S_draws))
        rng = np.random.default_rng(int(seed))
        u_init, h_init = self._smart_init()
        z_zero = (
            torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=self.device)
            if self.d_theta > 0 else None
        )

        def solve_layer2(h_vec: np.ndarray, u_start: np.ndarray, gtol: float = 1e-6, maxiter: int = 200):
            if self.q_u == 0:
                val, _, _, z_out = self.eval_neg_log_post(np.zeros(0), h_vec, z_cache=z_zero, need_grad=False)
                return -val, np.zeros(0), np.zeros((0, 0)), np.zeros(0, dtype=np.int64), z_out, True

            z_cur = [z_zero]

            def obj_u(u_vec: np.ndarray):
                val, gu, _, z_new = self.eval_neg_log_post(u_vec, h_vec, z_cache=z_cur[0], need_grad=True)
                z_cur[0] = z_new
                return val, gu

            r_u = optimize.minimize(
                obj_u, u_start.copy(), method="L-BFGS-B", jac=True,
                options={"ftol": 1e-10, "gtol": gtol, "maxiter": maxiter},
            )
            u_star = r_u.x
            H_u = self._hessian_u(u_star, h_vec, z_cur[0])
            L_perm, perm, logdet_H = rcm_cholesky(H_u)
            log_post_h = -float(r_u.fun) + 0.5 * self.q_u * _LOG_2PI - 0.5 * logdet_H
            ok_u = bool(r_u.success or r_u.status == 0)
            return log_post_h, u_star, L_perm, perm, z_cur[0], ok_u

        # Unified handling for dim_h == 0 and dim_h > 0
        if self.dim_h == 0:
            h0 = np.zeros(0, dtype=np.float64)
            log_ev, u_hat, L_perm, perm, z_hat, ok_u = solve_layer2(h0, u_init, gtol=1e-6, maxiter=250)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)
            draws_nat = self._to_natural_batch(draws_u, draws_h)
            est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
            vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
            if draws_nat.shape[1] == 1:
                vc = np.array([[float(vc)]])
            unit_mean, unit_sd = self._compute_unit_scores(u_hat, h0, z_hat)
            return FitResult(
                par_names=self.par_names,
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
                    "device": str(self.device),
                    "seed": int(seed),
                    "compile_sec": self.compile_sec,
                    "fit_sec": time.perf_counter() - t0,
                    "q_u": self.q_u,
                    "dim_h": 0,
                    "n_colors": self.n_colors,
                    "outer_method": "laplace",
                    "pareto_k_h": None,
                },
            )

        # dim_h > 0: outer MAP -> Hessian -> AGHQ (1-3D) or defensive Normal+t(6) antithetic PSIS (4-15D)
        u_mode_anchor = [u_init.copy()]
        inner_failures = [0]

        def neg_marginal_h_opt(h_vec: np.ndarray) -> float:
            lp, u_s, _, _, _, ok = solve_layer2(h_vec, u_mode_anchor[0], gtol=1e-6, maxiter=120)
            if ok and np.all(np.isfinite(u_s)):
                u_mode_anchor[0] = u_s
            return -lp

        res_h = optimize.minimize(
            neg_marginal_h_opt, h_init, method="BFGS",
            options={"gtol": 1e-3, "eps": 2e-3, "maxiter": 40},
        )
        h_hat = res_h.x
        lp0, u_hat_mode, _, _, z_hat_mode, ok_mode = solve_layer2(h_hat, u_mode_anchor[0], gtol=1e-7, maxiter=150)
        f0 = -lp0

        # Always reset warm-start to u_hat_mode for every FD Hessian perturbation (zero hysteresis!)
        def neg_marginal_h_fixed(h_vec: np.ndarray) -> float:
            lp, _, _, _, _, _ = solve_layer2(h_vec, u_hat_mode, gtol=1e-7, maxiter=120)
            return -lp

        H_h = np.zeros((self.dim_h, self.dim_h), dtype=np.float64)
        eps_h = 3e-3
        for i in range(self.dim_h):
            ei = np.zeros(self.dim_h)
            ei[i] = eps_h
            fp = neg_marginal_h_fixed(h_hat + ei)
            fm = neg_marginal_h_fixed(h_hat - ei)
            H_h[i, i] = max((fp - 2.0 * f0 + fm) / (eps_h**2), 0.25)
            for j in range(i + 1, self.dim_h):
                ej = np.zeros(self.dim_h)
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

        use_method = outer_method if outer_method != "auto" else ("aghq" if self.dim_h <= 3 else "psis")
        pareto_k = None
        if use_method == "aghq":
            n_pt = outer_gh if self.dim_h <= 2 else min(outer_gh, 3)
            Z_h, lw_h = gh_grid_nd(self.dim_h, n_pt)
            H_nodes = h_hat[None, :] + Z_h @ S_h.T
            M = H_nodes.shape[0]
            log_posts = np.zeros(M)
            u_stars = np.zeros((M, self.q_u))
            L_perm_list, perm_list = [], []
            for m in range(M):
                lp_m, u_m, L_m, p_m, _, ok_m = solve_layer2(H_nodes[m], u_hat_mode, gtol=1e-6, maxiter=120)
                if not ok_m:
                    inner_failures[0] += 1
                log_posts[m] = lp_m
                u_stars[m] = u_m
                L_perm_list.append(L_m)
                perm_list.append(p_m)
            log_phi_h = -0.5 * np.sum(Z_h**2, axis=1) - 0.5 * self.dim_h * _LOG_2PI
            log_unnorm = log_posts + log_det_S + lw_h - log_phi_h
            mx = float(np.max(log_unnorm))
            log_ev = mx + float(np.log(np.sum(np.exp(log_unnorm - mx))))
            weights = np.exp(log_unnorm - log_ev)
        else:
            df_t = 6.0
            scale_mult = np.ones(self.dim_h, dtype=np.float64)
            for k_ax in range(self.dim_h):
                e_ax = np.zeros(self.dim_h)
                e_ax[k_ax] = 2.5
                lp_p, _, _, _, _, _ = solve_layer2(h_hat + S_h @ e_ax, u_hat_mode, gtol=1e-6, maxiter=100)
                lp_m, _, _, _, _, _ = solve_layer2(h_hat - S_h @ e_ax, u_hat_mode, gtol=1e-6, maxiter=100)
                # Use max() so ANY asymmetric heavy side (drop > -2.0 vs Gaussian -3.125) widens proposal
                if max(lp_p - lp0, lp_m - lp0) > -2.0:
                    scale_mult[k_ax] = 1.25
            S_prop = S_h * scale_mult[None, :]
            log_det_Sprop = float(np.sum(np.log(np.diag(S_prop))))

            half_M = max(32, int(M_psis) // 2)
            M_norm = half_M // 2
            M_t = half_M - M_norm
            w_mix_norm = float(M_norm) / float(half_M)
            w_mix_t = float(M_t) / float(half_M)
            z_norm_half = rng.standard_normal((M_norm, self.dim_h))
            z_t_raw = rng.standard_normal((M_t, self.dim_h))
            chi_t = rng.chisquare(df_t, size=(M_t, 1))
            z_t_half = z_t_raw / np.sqrt(chi_t / df_t)
            Z_half = np.vstack([z_norm_half, z_t_half])
            Z_all = np.vstack([Z_half, -Z_half])
            M = Z_all.shape[0]

            r2 = np.sum(Z_all**2, axis=1)
            lp_n = -0.5 * r2 - 0.5 * self.dim_h * _LOG_2PI
            lp_t = (
                math.lgamma(0.5 * (df_t + self.dim_h)) - math.lgamma(0.5 * df_t)
                - 0.5 * self.dim_h * math.log(df_t * math.pi)
                - 0.5 * (df_t + self.dim_h) * np.log1p(r2 / df_t)
            )
            log_q_h = np.logaddexp(math.log(w_mix_norm) + lp_n, math.log(w_mix_t) + lp_t) - log_det_Sprop

            H_nodes = h_hat[None, :] + Z_all @ S_prop.T
            log_posts = np.zeros(M)
            u_stars = np.zeros((M, self.q_u))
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

        # Stringer et al. (2023) Algorithm 1 joint draws
        idx_s = rng.choice(M, size=S_draws, replace=True, p=weights)
        draws_h = H_nodes[idx_s]
        draws_u = np.zeros((S_draws, self.q_u), dtype=np.float64)
        for m in np.unique(idx_s):
            rows = np.where(idx_s == m)[0]
            draws_u[rows] = sample_from_rcm_cholesky(L_perm_list[m], perm_list[m], u_stars[m], len(rows), rng)

        draws_nat = self._to_natural_batch(draws_u, draws_h)
        est = draws_nat.mean(axis=0)
        vc = np.cov(draws_nat, rowvar=False)
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])

        unit_mean, unit_sd = self._compute_unit_scores(u_hat_mode, h_hat, z_hat_mode)
        # BFGS with finite-difference gradient occasionally exits status=2 (precision loss) right at the mode;
        # accept if gradient norm is small and outer mode + finite log_ev succeeded.
        g_norm_h = float(np.max(np.abs(res_h.jac))) if hasattr(res_h, "jac") and res_h.jac is not None else 0.0
        outer_ok = bool((res_h.success or g_norm_h < 1e-1) and ok_mode and np.isfinite(log_ev))
        return FitResult(
            par_names=self.par_names,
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
                "device": str(self.device),
                "seed": int(seed),
                "compile_sec": self.compile_sec,
                "fit_sec": time.perf_counter() - t0,
                "q_u": self.q_u,
                "dim_h": self.dim_h,
                "n_colors": self.n_colors,
                "outer_method": use_method,
                "outer_nodes": int(M),
                "pareto_k_h": pareto_k,
                "inner_failures": int(inner_failures[0]),
            },
        )

    def fit_vi(
        self,
        method: str = "gva",
        K: int = 16,
        batch: int = 500,
        steps: int = 600,
        lr: float = 0.04,
        S_draws: int = 1000,
        seed: int = 1,
        **_: Any,
    ) -> FitResult:
        """
        Learned per-unit Gaussian Variational Inference (`gva`, `iwvi`) for high-dim d_theta > 3.
        Requires d_theta > 0 and dim_h == 0 (otherwise use cvb() or jaba::gibbs()).
        Uses fit-local torch.Generator (zero global RNG mutation), cosine LR decay, grad clipping,
        and sliding-window ELBO convergence check.
        """
        if self.d_theta <= 0:
            raise ValueError(f"{method}() requires continuous Layer 1 latents (d_theta > 0); use cvb().")
        if self.dim_h > 0:
            raise ValueError(f"{method}() requires dim_h == 0 (got {self.dim_h}); use cvb() or jaba::gibbs().")

        t0 = time.perf_counter()
        S_draws = max(2, int(S_draws))
        rng = np.random.default_rng(int(seed))
        gen = torch.Generator(device=self.device).manual_seed(int(seed))

        u_init, _ = self._smart_init()
        u_param = torch.tensor(u_init, dtype=torch.float64, device=self.device, requires_grad=(self.q_u > 0))
        h0_t = torch.zeros(0, dtype=torch.float64, device=self.device)
        mu_z = torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=self.device, requires_grad=True)
        log_sd_z = torch.full((self.n_units, self.d_theta), -0.3, dtype=torch.float64, device=self.device, requires_grad=True)

        opt_params = [mu_z, log_sd_z] + ([u_param] if self.q_u > 0 else [])
        opt = torch.optim.Adam(opt_params, lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

        obs_units = torch.nonzero(self.has_obs_unit, as_tuple=False).squeeze(-1)
        n_active = int(obs_units.numel())
        use_mb = (method == "iwvi") and (int(batch) > 0) and (int(batch) < n_active)
        K_mc = max(2, int(K))
        recent_elbo: List[float] = []

        for _ in range(int(steps)):
            opt.zero_grad()
            param_env, obs_env, lp_u, _ = self._unpack_env(u_param, h0_t)
            if use_mb:
                perm_b = torch.randperm(n_active, generator=gen, device=self.device)[: int(batch)]
                b_idx = obs_units[perm_b]
                scale_n = float(n_active) / float(len(b_idx))
            else:
                b_idx = obs_units if n_active < self.n_units else None
                scale_n = 1.0

            mu_b = mu_z[b_idx] if b_idx is not None else mu_z
            lsd_b = torch.clamp(log_sd_z[b_idx] if b_idx is not None else log_sd_z, -5.0, 2.5)
            sd_b = torch.exp(lsd_b)

            eps = torch.randn((mu_b.shape[0], K_mc, self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
            z_s = mu_b.unsqueeze(1) + sd_b.unsqueeze(1) * eps
            lj = self._unit_log_joint_cont(z_s, param_env, obs_env, unit_idx=b_idx)
            if method == "iwvi":
                log_q = -0.5 * (eps**2).sum(dim=2) - lsd_b.sum(dim=1, keepdim=True) - 0.5 * self.d_theta * _LOG_2PI
                iw = torch.logsumexp(lj - log_q, dim=1) - math.log(float(K_mc))
                unit_obj = iw.sum() * scale_n
            else:
                ent_i = 0.5 * self.d_theta * (1.0 + _LOG_2PI) + lsd_b.sum(dim=1)
                unit_obj = (lj.mean(dim=1) + ent_i).sum() * scale_n

            elbo = unit_obj + lp_u
            loss = -elbo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, max_norm=20.0)
            opt.step()
            sched.step()
            recent_elbo.append(float(elbo.item()))

        # Full-dataset final ELBO / IWAE estimate
        u_hat = u_param.detach().cpu().numpy()
        mu_det = mu_z.detach()
        lsd_det = torch.clamp(log_sd_z.detach(), -5.0, 2.5)
        sd_det = torch.exp(lsd_det)
        with torch.no_grad():
            p_env, o_env, lp_u_f, _ = self._unpack_env(u_param.detach(), h0_t)
            eps_f = torch.randn((self.n_units, max(16, K_mc), self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
            z_f = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_f
            lj_f = self._unit_log_joint_cont(z_f, p_env, o_env)
            if method == "iwvi":
                lq_f = -0.5 * (eps_f**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * self.d_theta * _LOG_2PI
                u_val = torch.logsumexp(lj_f - lq_f, dim=1) - math.log(float(eps_f.shape[1]))
            else:
                u_val = lj_f.mean(dim=1) + 0.5 * self.d_theta * (1.0 + _LOG_2PI) + lsd_det.sum(dim=1)
            final_elbo = float(torch.where(self.has_obs_unit, u_val, torch.zeros_like(u_val)).sum().item() + lp_u_f.item())

        # Hessian wrt u using matching objective (ELBO or IWAE)
        if self.q_u > 0:
            eps_h = torch.randn((self.n_units, max(16, K_mc), self.d_theta), generator=gen, dtype=torch.float64, device=self.device)
            z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_h
            lq_h_fixed = -0.5 * (eps_h**2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * self.d_theta * _LOG_2PI

            def grad_u_vi(u_vec: np.ndarray) -> np.ndarray:
                ut = torch.as_tensor(u_vec, dtype=torch.float64, device=self.device).clone().requires_grad_(True)
                p_e, o_e, lp_u_e, _ = self._unpack_env(ut, h0_t)
                lj_e = self._unit_log_joint_cont(z_h_fixed, p_e, o_e)
                if method == "iwvi":
                    u_e = torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(eps_h.shape[1]))
                else:
                    u_e = lj_e.mean(dim=1)
                obj_e = torch.where(self.has_obs_unit, u_e, torch.zeros_like(u_e)).sum() + lp_u_e
                g = torch.autograd.grad(-obj_e, ut, allow_unused=True)[0]
                return np.zeros(self.q_u) if g is None else g.detach().cpu().numpy()

            H_u = eval_colored_hessian(grad_u_vi, u_hat, self.hess_rows, self.hess_cols, self.color_groups)
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)

        draws_nat = self._to_natural_batch(draws_u, np.zeros((S_draws, 0), dtype=np.float64))
        est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
        vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])

        with torch.no_grad():
            p_env, _, _, _ = self._unpack_env(u_param.detach(), h0_t)
            means, sds = [], []
            col_at = 0
            for spec_c in self.l1_cont:
                nc = int(spec_c.get("n_cols", 1))
                mu_k = eval_ast(spec_c["mean_ast"], p_env, context="unit", device=self.device)
                sd_k = eval_ast(spec_c["sd_ast"], p_env, context="unit", device=self.device)
                for cc in range(nc):
                    means.append((mu_k + sd_k * mu_det[:, col_at + cc]).cpu().numpy())
                    sds.append((torch.abs(sd_k) * sd_det[:, col_at + cc]).cpu().numpy())
                col_at += nc
            unit_mean = np.column_stack(means)
            unit_sd = np.column_stack(sds)

        # Sliding-window ELBO convergence check
        w_len = min(40, len(recent_elbo) // 4)
        conv_ok = bool(np.isfinite(final_elbo))
        if w_len >= 5 and conv_ok:
            prev_m = float(np.mean(recent_elbo[-2 * w_len : -w_len]))
            curr_m = float(np.mean(recent_elbo[-w_len:]))
            rel_chg = abs(curr_m - prev_m) / max(abs(curr_m), 1.0)
            conv_ok = bool(np.isfinite(rel_chg) and rel_chg < 0.05)

        return FitResult(
            par_names=self.par_names,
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
                "device": str(self.device),
                "seed": int(seed),
                "compile_sec": self.compile_sec,
                "fit_sec": time.perf_counter() - t0,
                "q_u": self.q_u,
                "dim_h": 0,
                "n_colors": self.n_colors,
                "outer_method": method,
                "pareto_k_h": None,
                "steps": int(steps),
            },
        )
