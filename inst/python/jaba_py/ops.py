"""
Stateless mathematical primitives & extension registries for pyjaba (float64 PyTorch + NumPy):
  - BIJECTOR_REGISTRY / @register_bijector (single unified PyTorch source of truth for AD & draws)
  - PRIOR_REGISTRY    / @register_prior
  - OUTCOME_REGISTRY  / @register_outcome
  - Gauss-Hermite quadrature grids
  - Vehtari et al. (2024) PSIS + Zhang & Stephens (2009) GPD Pareto-k
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg as _sp_linalg
import torch
import torch.nn.functional as F

MIN_TORCH_VERSION: Tuple[int, int] = (2, 0)
_LOG_2PI = math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)

_USE_COMPILED_KERNELS: bool = False
_COMPILED_OUTCOME_CACHE: Dict[Tuple[str, str], Callable[..., torch.Tensor]] = {}
_COMPILED_FN_CACHE: Dict[Tuple[int, bool, str], Any] = {}
_COMPILE_RUNTIME_OK: Optional[bool] = None


def torch_version_tuple() -> Tuple[int, int]:
    """Return (major, minor) tuple for the installed PyTorch runtime."""
    base = str(torch.__version__).split("+", 1)[0].split("a", 1)[0].split("b", 1)[0].split("rc", 1)[0]
    parts = base.split(".")
    return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)


def ensure_torch_2x() -> None:
    """Enforce PyTorch >= 2.0 requirement."""
    ver = torch_version_tuple()
    if ver < MIN_TORCH_VERSION:
        raise RuntimeError(
            f"pyjaba requires PyTorch >= {MIN_TORCH_VERSION[0]}.{MIN_TORCH_VERSION[1]} "
            f"(found {torch.__version__}). Please upgrade with: pip install 'torch>=2.1'"
        )


def torch_compile_available() -> bool:
    """Return True if PyTorch 2.x torch.compile() is present and not disabled by runtime failure."""
    if _COMPILE_RUNTIME_OK is False:
        return False
    return torch_version_tuple() >= (2, 0) and hasattr(torch, "compile")


def resolve_compile_flag(
    compile_opt: Any,
    n_obs: int = 0,
    steps: int = 0,
    device: Optional[torch.device] = None,
) -> bool:
    """
    Resolve compile='auto' | 'on' | 'off' | bool into a boolean.
    'auto' activates torch.compile on CUDA or large-scale workloads (n_obs >= 50,000 and steps >= 150)
    so small sub-second CPU fits avoid one-time TorchInductor warmup overhead.
    """
    if not torch_compile_available():
        return False
    if isinstance(compile_opt, bool):
        return compile_opt
    mode = str(compile_opt or "auto").strip().lower()
    if mode in ("on", "true", "1", "yes"):
        return True
    if mode in ("off", "false", "0", "no"):
        return False
    if mode == "auto":
        is_cuda = (device is not None) and (str(device).startswith("cuda"))
        return bool(is_cuda or (int(n_obs) >= 50_000 and int(steps) >= 150))
    raise ValueError(f"Unsupported compile option '{compile_opt}' (use 'auto', 'off', 'on', True, or False).")


def maybe_compile(
    obj: Any,
    enabled: bool = False,
    dynamic: bool = True,
    mode: str = "default",
) -> Tuple[Any, bool]:
    """
    Wrap a callable or nn.Module with PyTorch 2.x torch.compile() when `enabled=True`.
    Caches non-Module callables across calls in persistent workers and falls back cleanly
    to eager execution if TorchInductor is unavailable on the host.
    """
    global _COMPILE_RUNTIME_OK
    if not enabled or not torch_compile_available():
        return obj, False
    is_mod = isinstance(obj, torch.nn.Module)
    key = (id(obj), bool(dynamic), str(mode))
    if not is_mod and key in _COMPILED_FN_CACHE:
        return _COMPILED_FN_CACHE[key], True
    try:
        compiled = torch.compile(obj, dynamic=dynamic, mode=mode)
        if not is_mod:
            _COMPILED_FN_CACHE[key] = compiled
        _COMPILE_RUNTIME_OK = True
        return compiled, True
    except Exception:
        _COMPILE_RUNTIME_OK = False
        return obj, False


@contextmanager
def compiled_kernels(enabled: bool):
    """Enable TorchInductor-compiled inner outcome kernels for first-order optimization loops."""
    global _USE_COMPILED_KERNELS
    prev = _USE_COMPILED_KERNELS
    _USE_COMPILED_KERNELS = bool(enabled and torch_compile_available())
    try:
        yield _USE_COMPILED_KERNELS
    finally:
        _USE_COMPILED_KERNELS = prev

BIJECTOR_REGISTRY: Dict[str, Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = {}
PRIOR_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}
OUTCOME_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}


def register_bijector(*names: str):
    """Register a custom unconstrained -> natural PyTorch bijector: fn(unc, shp, p_args) -> (nat, log_jac, aux_chol)."""
    def _dec(fn: Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]):
        for nm in names:
            BIJECTOR_REGISTRY[nm] = fn
        return fn
    return _dec


def register_prior(*names: str):
    """Register a custom prior log-density: fn(x, nat, log_jac, args, aux_chol) -> scalar Tensor."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            PRIOR_REGISTRY[nm] = fn
        return fn
    return _dec


def register_outcome(*names: str):
    """Register a custom outcome log-likelihood: fn(y, eta, valid_mask, link, extra) -> elementwise Tensor."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            OUTCOME_REGISTRY[nm] = fn
        return fn
    return _dec


def resolve_device(device: str = "cpu") -> torch.device:
    dev = str(device or "cpu").lower()
    if dev == "auto":
        return torch.device("cpu")
    if dev == "mps":
        raise ValueError(
            "pyjaba requires float64 precision, which Apple MPS does not support; "
            "use device='cpu' or device='cuda'."
        )
    if dev == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' requested but CUDA is not available in this Python environment.")
    return torch.device(dev)


# --- Gauss-Hermite quadrature ---

def gh_rule_standard_normal(n: int) -> Tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite.hermgauss(int(n))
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


def _lagrange_weights(z: np.ndarray, n: int) -> np.ndarray:
    """[S, n^d] weights interpolating node values of `gh_grid_nd(d, n)` at z [S, d] (held flat outside the grid)."""
    x = gh_rule_standard_normal(n)[0]
    out = np.ones((z.shape[0], 1), dtype=np.float64)
    for zk in np.clip(z, x[0], x[-1]).T:
        basis = np.stack([np.prod([np.ones_like(zk), *((zk - x[m]) / (x[j] - x[m]) for m in range(n) if m != j)], axis=0) for j in range(n)], axis=1)
        out = (out[:, :, None] * basis[:, None, :]).reshape(z.shape[0], -1)
    return out


# --- Vehtari et al. (2024) PSIS & GPD Pareto-k ---

def _gpd_pareto_k(tail_vals: np.ndarray) -> Tuple[float, np.ndarray]:
    """Zhang & Stephens (2009) empirical-Bayes GPD fit for Vehtari et al. (2024) PSIS."""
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
            k_b = -np.mean(np.log(arg))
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
    k_raw = float(np.mean(np.log(np.maximum(1.0 - b_hat * x, 1e-300))))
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
    lw = np.asarray(log_w, dtype=np.float64)
    M = len(lw)
    if M == 0 or np.any(np.isnan(lw)) or np.any(np.isposinf(lw)) or not np.any(np.isfinite(lw)):
        w_bad = np.full(M, np.nan, dtype=np.float64)
        return w_bad, float("inf"), float("nan")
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


# --- Unified PyTorch Bijectors (single source of truth for AD & post-sampling!) ---

def reshape_fortran(flat_1d: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
    if len(shape) == 0:
        return flat_1d.reshape(())
    if len(shape) == 1:
        return flat_1d.reshape(()) if shape[0] == 1 else flat_1d
    rev = tuple(reversed(shape))
    return flat_1d.reshape(rev).permute(*reversed(range(len(shape))))


def flatten_fortran_np(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.ravel(order="F")


def corr_cholesky_from_unc(unc: torch.Tensor, D: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stan CPC stick-breaking map: unc [D(D-1)/2] -> (R = L L^T, L, log|det dL/dunc|).
    Uses log-space `log_rem` accumulation to avoid underflow for large |u_ij| > 20.
    """
    dev = unc.device
    if D < 2:
        one = torch.ones((D, D), dtype=torch.float64, device=dev)
        return one, one, torch.tensor(0.0, dtype=torch.float64, device=dev)
    rows: List[List[torch.Tensor]] = [
        [torch.tensor(0.0, dtype=torch.float64, device=dev) for _ in range(D)] for _ in range(D)
    ]
    rows[0][0] = torch.tensor(1.0, dtype=torch.float64, device=dev)
    log_jac = torch.tensor(0.0, dtype=torch.float64, device=dev)
    k = 0
    for i in range(1, D):
        log_rem = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for j in range(i):
            u_ij = unc[k]
            k += 1
            z = torch.tanh(u_ij)
            log_dz = math.log(4.0) + 2.0 * u_ij - 2.0 * F.softplus(2.0 * u_ij)
            log_jac = log_jac + log_dz + 0.5 * log_rem
            rows[i][j] = z * torch.exp(0.5 * log_rem)
            log_rem = log_rem + log_dz
        rows[i][i] = torch.exp(0.5 * log_rem)
    L = torch.stack([torch.stack(r) for r in rows], dim=0)
    return L @ L.T, L, log_jac


def cov_cholesky_from_unc(unc: torch.Tensor, D: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map unc [D + D(D-1)/2] -> (Phi = L L^T, L, log|det dPhi/dunc|)."""
    dev = unc.device
    log_diag = torch.clamp(unc[:D], -10.0, 10.0)
    diag_vals = torch.exp(log_diag)
    rows: List[List[torch.Tensor]] = [
        [torch.tensor(0.0, dtype=torch.float64, device=dev) for _ in range(D)] for _ in range(D)
    ]
    k = D
    for i in range(D):
        for j in range(i):
            rows[i][j] = unc[k]
            k += 1
        rows[i][i] = diag_vals[i]
    L = torch.stack([torch.stack(r) for r in rows], dim=0)
    weights = torch.tensor([float(D - i + 1) for i in range(D)], dtype=torch.float64, device=dev)
    log_jac = float(D) * math.log(2.0) + (weights * log_diag).sum()
    return L @ L.T, L, log_jac


def ordered_transform(x_mat: torch.Tensor, axis_1based: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cumulative exp-gap ordered transform along axis (1-based axis -> 0-based Python axis)."""
    ax = max(0, int(axis_1based) - 1)
    if x_mat.ndim == 0 or ax >= x_mat.ndim or x_mat.shape[ax] <= 1:
        return x_mat, torch.tensor(0.0, dtype=torch.float64, device=x_mat.device)
    slices = torch.unbind(x_mat, dim=ax)
    out = [slices[0]]
    lj = torch.tensor(0.0, dtype=torch.float64, device=x_mat.device)
    for k in range(1, len(slices)):
        sk = torch.clamp(slices[k], -12.0, 12.0)
        out.append(out[-1] + torch.exp(sk))
        lj = lj + sk.sum()
    return torch.stack(out, dim=ax), lj


@register_bijector("identity")
def _bij_identity(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    return reshape_fortran(unc, shp), torch.tensor(0.0, dtype=torch.float64, device=unc.device), None


@register_bijector("log", "positive")
def _bij_log(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    return reshape_fortran(torch.exp(unc), shp), unc.sum(), None


@register_bijector("logit", "unit_interval")
def _bij_logit(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    lj = (-F.softplus(-unc) - F.softplus(unc)).sum()
    return reshape_fortran(torch.sigmoid(unc), shp), lj, None


@register_bijector("interval")
def _bij_interval(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    dev = unc.device
    lo = p_args[0] if len(p_args) >= 1 else torch.tensor(0.0, dtype=torch.float64, device=dev)
    hi = p_args[1] if len(p_args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    nat = lo + (hi - lo) * torch.sigmoid(unc)
    lj = (torch.log(torch.clamp(hi - lo, min=1e-15)) - F.softplus(-unc) - F.softplus(unc)).sum()
    return reshape_fortran(nat, shp), lj, None


@register_bijector("simplex")
def _bij_simplex(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    z = torch.cat([unc, torch.zeros(1, dtype=torch.float64, device=unc.device)])
    log_pi = F.log_softmax(z, dim=0)
    return reshape_fortran(torch.exp(log_pi), shp), log_pi.sum(), None


@register_bijector("corr")
def _bij_corr(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    R, L, lj = corr_cholesky_from_unc(unc, shp[0])
    return R, lj, L


@register_bijector("corr_cholesky")
def _bij_corr_chol(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    _, L, lj = corr_cholesky_from_unc(unc, shp[0])
    return L, lj, L


@register_bijector("cov")
def _bij_cov(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    Phi, L, lj = cov_cholesky_from_unc(unc, shp[0])
    return Phi, lj, L


def biject_block(
    unc: torch.Tensor,
    blk: Dict[str, Any],
    shp: Tuple[int, ...],
    p_args: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Single unified unconstrained -> natural bijector used by BOTH autograd AND post-sampling
    natural-scale conversion (eliminates PyTorch vs NumPy bijector drift!).
    Returns (nat_shaped, log_jac, aux_chol, free_nat_1d).
    """
    bij = blk["bijector"]
    dev = unc.device
    fix_raw = blk.get("fix_vals")
    ord_ax = blk.get("ordered_axis")

    if fix_raw is not None:
        fix_np = np.asarray(
            [np.nan if (v is None or isinstance(v, str)) else float(v) for v in fix_raw],
            dtype=np.float64,
        )
        free_mask = np.isnan(fix_np)
        if ord_ax is not None and int(free_mask.sum()) > 0:
            raise ValueError("Partial fix() combined with ordered_axis is not supported")
        if bij not in ("identity", "log", "positive", "logit", "unit_interval", "interval"):
            raise ValueError(f"fix() is not supported with structured bijector '{bij}'")
        bij_fn = BIJECTOR_REGISTRY[bij]
        free_nat, lj, _ = bij_fn(unc, (int(free_mask.sum()),), p_args)
        free_nat = free_nat.reshape(-1)
        elems: List[torch.Tensor] = []
        k_free = 0
        for idx_el in range(len(fix_np)):
            if free_mask[idx_el]:
                elems.append(free_nat[k_free])
                k_free += 1
            else:
                elems.append(torch.tensor(float(fix_np[idx_el]), dtype=torch.float64, device=dev))
        return reshape_fortran(torch.stack(elems, dim=0), shp), lj, None, free_nat

    if ord_ax is not None:
        raw_mat = reshape_fortran(unc, shp)
        if bij == "identity":
            nat_ord, lj = ordered_transform(raw_mat, int(ord_ax))
            return nat_ord, lj, None, None
        if bij in ("log", "positive"):
            ax_py = int(ord_ax) - 1
            if raw_mat.ndim == 0 or raw_mat.shape[ax_py] <= 1:
                return torch.exp(raw_mat), raw_mat.sum(), None, None
            sl_first = [slice(None)] * raw_mat.ndim
            sl_first[ax_py] = slice(0, 1)
            sl_rest = [slice(None)] * raw_mat.ndim
            sl_rest[ax_py] = slice(1, None)
            first_raw = raw_mat[tuple(sl_first)]
            rest_raw = raw_mat[tuple(sl_rest)]
            parts = torch.cat([torch.exp(first_raw), torch.exp(rest_raw)], dim=ax_py)
            nat_ord = torch.cumsum(parts, dim=ax_py)
            lj = raw_mat.sum()
            return nat_ord, lj, None, None
        raise ValueError(f"ordered_axis is not supported with bijector '{bij}'")

    if bij not in BIJECTOR_REGISTRY:
        raise ValueError(f"Unsupported bijector '{bij}'. Registered: {sorted(BIJECTOR_REGISTRY)}")
    nat, lj, aux_chol = BIJECTOR_REGISTRY[bij](unc, shp, p_args)
    return nat, lj, aux_chol, None


# --- Built-in Prior Registry ---

@register_prior("normal")
def _prior_normal(x, nat, log_jac, args, aux_chol):
    dev = x.device
    mu = args[0] if len(args) >= 1 else torch.tensor(0.0, dtype=torch.float64, device=dev)
    sd = args[1] if len(args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    return (-0.5 * ((x - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI).sum() + log_jac


@register_prior("lognormal")
def _prior_lognormal(x, nat, log_jac, args, aux_chol):
    dev = x.device
    mu = args[0] if len(args) >= 1 else torch.tensor(0.0, dtype=torch.float64, device=dev)
    sd = args[1] if len(args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    lx = torch.log(x)
    return (-0.5 * ((lx - mu) / sd) ** 2 - lx - torch.log(sd) - 0.5 * _LOG_2PI).sum() + log_jac


@register_prior("half_normal")
def _prior_half_normal(x, nat, log_jac, args, aux_chol):
    dev = x.device
    sd = args[0] if len(args) >= 1 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    return (math.log(2.0) - 0.5 * _LOG_2PI - torch.log(sd) - 0.5 * (x / sd) ** 2).sum() + log_jac


@register_prior("half_t")
def _prior_half_t(x, nat, log_jac, args, aux_chol):
    dev = x.device
    df = args[0] if len(args) >= 1 else torch.tensor(3.0, dtype=torch.float64, device=dev)
    sd = args[1] if len(args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    lp = (
        math.log(2.0) + torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df)
        - 0.5 * torch.log(df * math.pi) - torch.log(sd)
        - 0.5 * (df + 1.0) * torch.log1p((x / sd) ** 2 / df)
    )
    return lp.sum() + log_jac


@register_prior("gamma")
def _prior_gamma(x, nat, log_jac, args, aux_chol):
    dev = x.device
    shape = args[0] if len(args) >= 1 else torch.tensor(2.0, dtype=torch.float64, device=dev)
    rate = args[1] if len(args) >= 2 else torch.tensor(2.0, dtype=torch.float64, device=dev)
    return (shape * torch.log(rate) - torch.lgamma(shape) + (shape - 1.0) * torch.log(x) - rate * x).sum() + log_jac


@register_prior("exponential")
def _prior_exponential(x, nat, log_jac, args, aux_chol):
    dev = x.device
    rate = args[0] if len(args) >= 1 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    return (torch.log(rate) - rate * x).sum() + log_jac


@register_prior("beta")
def _prior_beta(x, nat, log_jac, args, aux_chol):
    dev = x.device
    a = args[0] if len(args) >= 1 else torch.tensor(2.0, dtype=torch.float64, device=dev)
    b = args[1] if len(args) >= 2 else torch.tensor(2.0, dtype=torch.float64, device=dev)
    log_b = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    lp = (a - 1.0) * torch.log(torch.clamp(x, 1e-15, 1.0)) + (b - 1.0) * torch.log(torch.clamp(1.0 - x, 1e-15, 1.0)) - log_b
    return lp.sum() + log_jac


@register_prior("uniform")
def _prior_uniform(x, nat, log_jac, args, aux_chol):
    dev = x.device
    lo = args[0] if len(args) >= 1 else torch.tensor(0.0, dtype=torch.float64, device=dev)
    hi = args[1] if len(args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    return (-torch.log(torch.clamp(hi - lo, min=1e-15)) * x.numel()) + log_jac


@register_prior("dirichlet")
def _prior_dirichlet(x, nat, log_jac, args, aux_chol):
    alpha = args[0]
    if alpha.ndim == 0:
        alpha = alpha.expand_as(nat)
    log_norm = torch.lgamma(alpha.sum()) - torch.lgamma(alpha).sum()
    return log_norm + ((alpha - 1.0) * torch.log(torch.clamp(nat, 1e-15, 1.0))).sum() + log_jac


@register_prior("lkj_corr", "lkj", "lkj_corr_cholesky")
def _prior_lkj(x, nat, log_jac, args, aux_chol):
    dev = nat.device
    eta = args[0] if len(args) >= 1 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    L = aux_chol if aux_chol is not None else torch.linalg.cholesky(nat)
    return torch.distributions.LKJCholesky(L.shape[0], eta).log_prob(L) + log_jac


@register_prior("inv_wishart")
def _prior_inv_wishart(x, nat, log_jac, args, aux_chol):
    dev = nat.device
    nu, Psi = args[0], args[1]
    L = aux_chol if aux_chol is not None else torch.linalg.cholesky(nat)
    D = L.shape[0]
    if Psi.ndim == 0:
        Psi = Psi * torch.eye(D, dtype=torch.float64, device=dev)
    logdet_Phi = 2.0 * torch.log(torch.diagonal(L)).sum()
    Linv_Psi = torch.linalg.solve_triangular(L, Psi, upper=False)
    Phi_inv_Psi = torch.linalg.solve_triangular(L.T, Linv_Psi, upper=True)
    tr_term = torch.diagonal(Phi_inv_Psi).sum()
    _, logdet_Psi = torch.linalg.slogdet(Psi)
    idx_d = torch.arange(1, D + 1, dtype=torch.float64, device=dev)
    mv_lgamma = 0.25 * D * (D - 1.0) * math.log(math.pi) + torch.lgamma(0.5 * (nu + 1.0 - idx_d)).sum()
    lp_iw = (
        0.5 * nu * logdet_Psi - 0.5 * nu * D * math.log(2.0) - mv_lgamma
        - 0.5 * (nu + D + 1.0) * logdet_Phi - 0.5 * tr_term
    )
    return lp_iw + log_jac


@register_prior("student_t", "t")
def _prior_student_t(x, nat, log_jac, args, aux_chol):
    dev = x.device
    df = args[0]
    mu = args[1] if len(args) >= 2 else torch.tensor(0.0, dtype=torch.float64, device=dev)
    sd = args[2] if len(args) >= 3 else torch.tensor(1.0, dtype=torch.float64, device=dev)
    lp = (
        torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df)
        - 0.5 * torch.log(df * math.pi) - torch.log(sd)
        - 0.5 * (df + 1.0) * torch.log1p(((x - mu) / sd) ** 2 / df)
    )
    return lp.sum() + log_jac


@register_prior("flat")
def _prior_flat(x, nat, log_jac, args, aux_chol):
    return log_jac


def log_prior_block(
    nat: torch.Tensor,
    log_jac: torch.Tensor,
    dist: str,
    args: List[torch.Tensor],
    aux_chol: Optional[torch.Tensor] = None,
    free_nat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if dist not in PRIOR_REGISTRY:
        raise ValueError(f"Unsupported prior distribution '{dist}'. Registered: {sorted(PRIOR_REGISTRY)}")
    x = free_nat if free_nat is not None else nat
    return PRIOR_REGISTRY[dist](x, nat, log_jac, args, aux_chol)


# --- Public Log-Likelihood Helpers & Outcome Registry ---

def bernoulli_logit_loglik(y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    y_f = y.to(torch.float64)
    return y_f * eta - F.softplus(eta)


def normal_loglik(y: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    y_f = y.to(torch.float64)
    sd_s = torch.clamp(sd, min=1e-12)
    return -0.5 * ((y_f - mu) / sd_s) ** 2 - torch.log(sd_s) - 0.5 * _LOG_2PI


def poisson_log_loglik(y: torch.Tensor, log_rate: torch.Tensor) -> torch.Tensor:
    y_f = y.to(torch.float64)
    return y_f * log_rate - torch.exp(torch.clamp(log_rate, max=30.0)) - torch.lgamma(y_f + 1.0)


def neg_binomial_log_loglik(y: torch.Tensor, log_mu: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    y_f = y.to(torch.float64)
    phi_s = torch.clamp(phi, min=1e-8)
    log_phi = torch.log(phi_s)
    return (
        torch.lgamma(y_f + phi_s) - torch.lgamma(phi_s) - torch.lgamma(y_f + 1.0)
        + phi_s * log_phi + y_f * log_mu
        - (y_f + phi_s) * torch.logaddexp(log_phi, log_mu)
    )


def ordered_logistic_loglik(y_1based: torch.Tensor, eta: torch.Tensor, cutpoints: torch.Tensor) -> torch.Tensor:
    cut = cutpoints
    while cut.ndim < eta.ndim + 1:
        cut = cut.unsqueeze(0)
    K_m1 = cut.shape[-1]
    y_t = y_1based
    while y_t.ndim < eta.ndim:
        y_t = y_t.unsqueeze(0)
    # Gather cutpoints and compute log_diff on the minimal (y, cut) broadcast shape (avoids Q-fold work!)
    yc_prefix = torch.broadcast_shapes(y_t.shape, cut.shape[:-1])
    cut_e = cut.expand(*yc_prefix, K_m1)
    y0 = torch.clamp(y_t.long() - 1, 0, K_m1).expand(yc_prefix)
    idx_lo = torch.clamp(y0 - 1, 0, K_m1 - 1).unsqueeze(-1)
    idx_hi = torch.clamp(y0, 0, K_m1 - 1).unsqueeze(-1)
    c_lo = torch.gather(cut_e, dim=-1, index=idx_lo).squeeze(-1)
    c_hi = torch.gather(cut_e, dim=-1, index=idx_hi).squeeze(-1)
    is_first = y0 == 0
    is_last = y0 == K_m1
    is_edge = is_first | is_last
    dk = torch.where(is_edge, torch.ones_like(c_hi), torch.clamp(c_hi - c_lo, min=1e-12))
    log_diff = torch.log(torch.clamp(-torch.expm1(-dk), min=1e-300))
    lp_hi = -F.softplus(eta - c_hi)
    lp_lo = -F.softplus(c_lo - eta)
    lp_mid = lp_hi + lp_lo + log_diff
    return torch.where(is_first, lp_hi, torch.where(is_last, lp_lo, lp_mid))


def partial_credit_loglik(
    y_1based: torch.Tensor,
    eta: torch.Tensor,
    steps: torch.Tensor,
    disc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    cut = steps
    while cut.ndim < eta.ndim + 1:
        cut = cut.unsqueeze(0)
    e_b, c_b = torch.broadcast_tensors(eta.unsqueeze(-1), cut)
    if disc is not None:
        d_s = disc if disc.ndim == eta.ndim + 1 else disc.unsqueeze(-1)
        st = d_s * (e_b - c_b)
    else:
        st = e_b - c_b
    zeros = torch.zeros_like(st[..., :1])
    log_probs = F.log_softmax(torch.cat([zeros, torch.cumsum(st, dim=-1)], dim=-1), dim=-1)
    K_m1 = log_probs.shape[-1] - 1
    y_idx = torch.clamp(y_1based.long() - 1, 0, K_m1).expand(log_probs.shape[:-1]).unsqueeze(-1)
    return torch.gather(log_probs, dim=-1, index=y_idx).squeeze(-1)


@register_outcome("bernoulli", "bern")
def _out_bernoulli(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    if link == "logit":
        return bernoulli_logit_loglik(y_s, eta_s)
    if link == "probit":
        return y_s * torch.special.log_ndtr(eta_s) + (1.0 - y_s) * torch.special.log_ndtr(-eta_s)
    if link == "cloglog":
        ec = torch.exp(torch.clamp(eta_s, -30.0, 20.0))
        return y_s * torch.log(torch.clamp(-torch.expm1(-ec), min=1e-300)) + (1.0 - y_s) * (-ec)
    p = torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
    return y_s * torch.log(p) + (1.0 - y_s) * torch.log1p(-p)


@register_outcome("bernoulli_3pl")
def _out_3pl(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    g_s = torch.clamp(torch.where(valid_mask, extra["g"], torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
    log_1mg = torch.log1p(-g_s)
    log_p1 = torch.logaddexp(torch.log(g_s), log_1mg - F.softplus(-eta_s))
    log_p0 = log_1mg - F.softplus(eta_s)
    return y_s * log_p1 + (1.0 - y_s) * log_p0


@register_outcome("bernoulli_4pl")
def _out_4pl(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    g_s = torch.clamp(torch.where(valid_mask, extra["g"], torch.full_like(eta_s, 0.2)), 1e-12, 1.0 - 1e-12)
    u_s = torch.clamp(torch.where(valid_mask, extra["u"], torch.full_like(eta_s, 0.9)), 1e-12, 1.0 - 1e-12)
    p = torch.clamp(g_s + (u_s - g_s) * torch.sigmoid(eta_s), 1e-12, 1.0 - 1e-12)
    return y_s * torch.log(p) + (1.0 - y_s) * torch.log1p(-p)


@register_outcome("normal")
def _out_normal(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    sd_s = torch.clamp(torch.where(valid_mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
    return normal_loglik(y_s, eta_s, sd_s)


@register_outcome("lognormal")
def _out_lognormal(y, eta, valid_mask, link, extra):
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    y_pos = torch.clamp(torch.where(valid_mask, y.to(torch.float64), torch.ones_like(eta_s)), min=1e-15)
    sd_s = torch.clamp(torch.where(valid_mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
    ly = torch.log(y_pos)
    return -0.5 * ((ly - eta_s) / sd_s) ** 2 - ly - torch.log(sd_s) - 0.5 * _LOG_2PI


@register_outcome("poisson")
def _out_poisson(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    log_lam = eta_s if link == "log" else torch.log(torch.clamp(eta_s, min=1e-12))
    return poisson_log_loglik(y_s, log_lam)


@register_outcome("negative_binomial", "neg_binomial")
def _out_neg_binomial(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    log_mu = eta_s if link == "log" else torch.log(torch.clamp(eta_s, min=1e-12))
    phi_raw = extra.get("phi", extra.get("size"))
    phi_s = torch.clamp(torch.where(valid_mask, phi_raw, torch.ones_like(eta_s)), min=1e-8)
    return neg_binomial_log_loglik(y_s, log_mu, phi_s)


@register_outcome("ordered_logistic", "ordlogit")
def _out_ordlogit(y, eta, valid_mask, link, extra):
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    y_safe = torch.where(valid_mask, y.to(torch.float64), torch.ones_like(y, dtype=torch.float64))
    return ordered_logistic_loglik(y_safe, eta_s, extra["cut"])


@register_outcome("ordered_probit", "ordprobit")
def _out_ordprobit(y, eta, valid_mask, link, extra):
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    cut = extra["cut"]
    while cut.ndim < eta_s.ndim + 1:
        cut = cut.unsqueeze(0)
    e_b, c_b = torch.broadcast_tensors(eta_s.unsqueeze(-1), cut)
    K_m1 = c_b.shape[-1]
    lp_first = torch.special.log_ndtr(c_b[..., 0] - e_b[..., 0])
    lp_last = torch.special.log_ndtr(e_b[..., -1] - c_b[..., -1])
    mids = []
    for k in range(1, K_m1):
        a_k = c_b[..., k - 1] - e_b[..., k - 1]
        b_k = c_b[..., k] - e_b[..., k]
        pos_a = a_k > 0.0
        p_lo = torch.where(pos_a, torch.special.ndtr(-b_k), torch.special.ndtr(a_k))
        p_hi = torch.where(pos_a, torch.special.ndtr(-a_k), torch.special.ndtr(b_k))
        mids.append(torch.log(torch.clamp(p_hi - p_lo, min=1e-300)))
    log_probs = torch.stack([lp_first, *mids, lp_last], dim=-1)
    y_idx = torch.clamp(
        torch.where(valid_mask, y.to(torch.float64), torch.ones_like(y, dtype=torch.float64)).long() - 1,
        0, K_m1,
    )
    return torch.gather(log_probs, dim=-1, index=y_idx.expand(log_probs.shape[:-1]).unsqueeze(-1)).squeeze(-1)


@register_outcome("partial_credit", "pcm", "gpcm")
def _out_pcm(y, eta, valid_mask, link, extra):
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    y_safe = torch.where(valid_mask, y.to(torch.float64), torch.ones_like(y, dtype=torch.float64))
    disc_t = extra.get("disc")
    if disc_t is not None:
        if disc_t.ndim == eta_s.ndim + 1:
            disc_s = torch.where(valid_mask.unsqueeze(-1), disc_t, torch.ones_like(disc_t))
        else:
            disc_s = torch.where(valid_mask, disc_t, torch.ones_like(eta_s))
    else:
        disc_s = None
    return partial_credit_loglik(y_safe, eta_s, extra["cut"], disc=disc_s)


@register_outcome("categorical", "cat")
def _out_cat(y, eta, valid_mask, link, extra):
    log_probs = F.log_softmax(eta, dim=-1) if link == "logit" else torch.log(torch.clamp(eta, min=1e-15))
    K_m1 = log_probs.shape[-1] - 1
    y_idx = torch.clamp(
        torch.where(valid_mask, y.to(torch.float64), torch.ones_like(y, dtype=torch.float64)).long() - 1,
        0, K_m1,
    )
    prefix = torch.broadcast_shapes(y_idx.shape, log_probs.shape[:-1])
    lp_b = log_probs.expand(*prefix, log_probs.shape[-1])
    return torch.gather(lp_b, dim=-1, index=y_idx.expand(prefix).unsqueeze(-1)).squeeze(-1)


@register_outcome("binomial", "binom")
def _out_binomial(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    n_s = torch.clamp(torch.where(valid_mask, extra["size"].to(torch.float64), torch.ones_like(eta_s)), min=1.0)
    log_choose = torch.lgamma(n_s + 1.0) - torch.lgamma(y_s + 1.0) - torch.lgamma(torch.clamp(n_s - y_s + 1.0, min=1.0))
    if link == "logit":
        return log_choose + y_s * eta_s - n_s * F.softplus(eta_s)
    p = torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
    return log_choose + y_s * torch.log(p) + (n_s - y_s) * torch.log1p(-p)


@register_outcome("exponential", "exp")
def _out_exponential(y, eta, valid_mask, link, extra):
    y_pos = torch.clamp(torch.where(valid_mask, y.to(torch.float64), torch.ones_like(eta)), min=1e-15)
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    if link == "log":
        return eta_s - torch.exp(torch.clamp(eta_s, max=30.0)) * y_pos
    rate = torch.clamp(eta_s, min=1e-12)
    return torch.log(rate) - rate * y_pos


@register_outcome("gamma")
def _out_gamma(y, eta, valid_mask, link, extra):
    y_pos = torch.clamp(torch.where(valid_mask, y.to(torch.float64), torch.ones_like(eta)), min=1e-15)
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    shape_s = torch.clamp(torch.where(valid_mask, extra["shape"], torch.ones_like(eta_s)), min=1e-8)
    if link == "log":
        # eta = log(mean), rate = shape / mean = shape * exp(-eta)
        log_rate = torch.log(shape_s) - eta_s
        rate = shape_s * torch.exp(torch.clamp(-eta_s, max=30.0))
    else:
        rate = torch.clamp(extra["rate"] if "rate" in extra else shape_s / torch.clamp(eta_s, min=1e-12), min=1e-12)
        log_rate = torch.log(rate)
    return shape_s * log_rate - torch.lgamma(shape_s) + (shape_s - 1.0) * torch.log(y_pos) - rate * y_pos


@register_outcome("beta")
def _out_beta(y, eta, valid_mask, link, extra):
    y_s = torch.clamp(torch.where(valid_mask, y.to(torch.float64), torch.full_like(eta, 0.5)), 1e-12, 1.0 - 1e-12)
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    phi_s = torch.clamp(torch.where(valid_mask, extra["phi"], torch.full_like(eta_s, 2.0)), min=1e-6)
    mu = torch.sigmoid(eta_s) if link == "logit" else torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
    a = torch.clamp(mu * phi_s, min=1e-8)
    b = torch.clamp((1.0 - mu) * phi_s, min=1e-8)
    return torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b) + (a - 1.0) * torch.log(y_s) + (b - 1.0) * torch.log1p(-y_s)


@register_outcome("student_t", "t")
def _out_student_t(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(y, dtype=torch.float64))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    df_s = torch.clamp(torch.where(valid_mask, extra["df"], torch.full_like(eta_s, 3.0)), min=1e-4)
    sd_s = torch.clamp(torch.where(valid_mask, extra["sd"], torch.ones_like(eta_s)), min=1e-12)
    return (
        torch.lgamma(0.5 * (df_s + 1.0)) - torch.lgamma(0.5 * df_s)
        - 0.5 * torch.log(df_s * math.pi) - torch.log(sd_s)
        - 0.5 * (df_s + 1.0) * torch.log1p(((y_s - eta_s) / sd_s) ** 2 / df_s)
    )


def _compiled_bernoulli_logit(y: torch.Tensor, eta: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    y_f = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(eta))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    return (y_f * eta_s - F.softplus(eta_s)) * valid_mask.to(torch.float64)


def _compiled_normal_identity(
    y: torch.Tensor, eta: torch.Tensor, sd: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    y_f = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(eta))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    sd_s = torch.clamp(torch.where(valid_mask, sd, torch.ones_like(eta_s)), min=1e-12)
    z = (y_f - eta_s) / sd_s
    return (-0.5 * _LOG_2PI - torch.log(sd_s) - 0.5 * z * z) * valid_mask.to(torch.float64)


def _compiled_poisson_log(y: torch.Tensor, eta: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    y_f = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(eta))
    eta_s = torch.clamp(torch.where(valid_mask, eta, torch.zeros_like(eta)), min=-30.0, max=30.0)
    return (y_f * eta_s - torch.exp(eta_s) - torch.lgamma(y_f + 1.0)) * valid_mask.to(torch.float64)


def outcome_loglik_safe(
    y: torch.Tensor,
    eta: torch.Tensor,
    valid_mask: torch.Tensor,
    dist: str,
    link: str,
    extra: Dict[str, torch.Tensor],
) -> torch.Tensor:
    global _COMPILE_RUNTIME_OK
    if dist not in OUTCOME_REGISTRY:
        raise ValueError(f"Unsupported outcome distribution '{dist}'. Registered: {sorted(OUTCOME_REGISTRY)}")
    if _USE_COMPILED_KERNELS and _COMPILE_RUNTIME_OK is not False and not torch.is_grad_enabled() or (
        _USE_COMPILED_KERNELS and _COMPILE_RUNTIME_OK is not False
    ):
        ckey = (dist, link)
        if ckey in (("bernoulli", "logit"), ("bern", "logit"), ("normal", "identity"), ("poisson", "log"), ("pois", "log")):
            try:
                fn_c = _COMPILED_OUTCOME_CACHE.get(ckey)
                if fn_c is None:
                    base_fn = (
                        _compiled_bernoulli_logit
                        if ckey[0] in ("bernoulli", "bern")
                        else (_compiled_normal_identity if ckey[0] == "normal" else _compiled_poisson_log)
                    )
                    fn_c = torch.compile(base_fn, dynamic=True)
                    _COMPILED_OUTCOME_CACHE[ckey] = fn_c
                vm_b = valid_mask.to(torch.bool)
                if ckey[0] == "normal":
                    return fn_c(y, eta, extra["sd"], vm_b)
                return fn_c(y, eta, vm_b)
            except Exception:
                _COMPILE_RUNTIME_OK = False
    ll = OUTCOME_REGISTRY[dist](y, eta, valid_mask, link, extra)
    return ll * valid_mask.to(torch.float64)


# ---------------------------------------------------------------------------
# Shared Layer 3 Outer Integration Primitives (AGHQ + Antithetic Vehtari PSIS)
# ---------------------------------------------------------------------------

def finite_diff_hessian(
    x0: np.ndarray,
    f0: float,
    fn: Callable[[np.ndarray], float],
    eps: float = 3e-3,
    min_diag: float = 0.25,
) -> np.ndarray:
    """Symmetric central finite-difference Hessian for low-dimensional outer hyperparameter mode."""
    d = int(len(x0))
    H = np.zeros((d, d), dtype=np.float64)
    h_step = float(eps)
    for i in range(d):
        ei = np.zeros(d, dtype=np.float64)
        ei[i] = h_step
        fp = float(fn(x0 + ei))
        fm = float(fn(x0 - ei))
        H[i, i] = max((fp - 2.0 * float(f0) + fm) / (h_step ** 2), float(min_diag))
        for j in range(i + 1, d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = h_step
            fpp = float(fn(x0 + ei + ej))
            fpm = float(fn(x0 + ei - ej))
            fmp = float(fn(x0 - ei + ej))
            fmm = float(fn(x0 - ei - ej))
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h_step ** 2)
    return H


def integrate_layer3_outer(
    h_hat: np.ndarray,
    H_h: np.ndarray,
    lp0: float,
    q_u: int,
    eval_node: Callable[[np.ndarray, int], Tuple[float, np.ndarray, Any, bool]],
    sample_node: Callable[[Any, np.ndarray, int, np.random.Generator], np.ndarray],
    *,
    outer_method: str = "auto",
    outer_gh: int = 5,
    M_psis: int = 800,
    k_stop: float = 0.7,
    S_draws: int = 1000,
    rng: np.random.Generator,
    check_heavy_tails: bool = True,
    k_stop_hint: str = "",
) -> Dict[str, Any]:
    """
    Shared Layer 3 outer hyperparameter integration and joint posterior resampling.

    Supports product adaptive Gauss-Hermite quadrature (`aghq`, default for `dim_h <= 3`)
    and antithetic Normal + Student-t(df=6) Vehtari PSIS importance sampling (`psis`,
    default for `dim_h > 3`) with optional heavy-tail axis scale inflation.

    `eval_node(h_vec, maxiter)` must return `(log_post_h, u_star, factor_obj, ok_flag)`.
    `sample_node(factor_obj, u_star, n_rows, rng)` must return `[n_rows, q_u]` draws.
    """
    dim_h = int(len(h_hat))
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H_h + H_h.T))
    H_h_pd = eigvecs @ np.diag(np.maximum(eigvals, 0.25)) @ eigvecs.T
    V_h = np.linalg.inv(H_h_pd)
    S_h = _sp_linalg.cholesky(0.5 * (V_h + V_h.T), lower=True)
    log_det_S = float(np.sum(np.log(np.diag(S_h))))

    use_method = outer_method if outer_method != "auto" else ("aghq" if dim_h <= 3 else "psis")
    pareto_k: Optional[float] = None
    inner_failures = 0

    if use_method == "aghq":
        n_pt = int(outer_gh)
        Z_h, lw_h = gh_grid_nd(dim_h, n_pt)
        H_nodes = h_hat[None, :] + Z_h @ S_h.T
        M = int(H_nodes.shape[0])
        log_posts = np.zeros(M, dtype=np.float64)
        u_stars = np.zeros((M, int(q_u)), dtype=np.float64)
        factors: List[Any] = []
        for m in range(M):
            lp_m, u_m, fac_m, ok_m = eval_node(H_nodes[m], 120)
            if not ok_m:
                inner_failures += 1
            log_posts[m] = lp_m
            u_stars[m] = u_m
            factors.append(fac_m)
        log_phi_h = -0.5 * np.sum(Z_h ** 2, axis=1) - 0.5 * dim_h * _LOG_2PI
        log_unnorm = log_posts + log_det_S + lw_h - log_phi_h
        mx = float(np.max(log_unnorm))
        log_ev = mx + float(np.log(np.sum(np.exp(log_unnorm - mx))))
        weights = np.exp(log_unnorm - log_ev)
    else:
        df_t = 6.0
        scale_mult = np.ones(dim_h, dtype=np.float64)
        if check_heavy_tails:
            for k_ax in range(dim_h):
                e_ax = np.zeros(dim_h, dtype=np.float64)
                e_ax[k_ax] = 2.5
                lp_p, _, _, _ = eval_node(h_hat + S_h @ e_ax, 100)
                lp_m, _, _, _ = eval_node(h_hat - S_h @ e_ax, 100)
                if max(lp_p - lp0, lp_m - lp0) > -2.0:
                    scale_mult[k_ax] = 1.25
        S_prop = S_h * scale_mult[None, :]
        log_det_Sprop = float(np.sum(np.log(np.diag(S_prop))))

        half_M = max(32, int(M_psis) // 2)
        M_norm = half_M // 2
        M_t = half_M - M_norm
        w_mix_norm = float(M_norm) / float(half_M)
        w_mix_t = float(M_t) / float(half_M)
        z_norm_half = rng.standard_normal((M_norm, dim_h))
        z_t_raw = rng.standard_normal((M_t, dim_h))
        chi_t = rng.chisquare(df_t, size=(M_t, 1))
        Z_half = np.vstack([z_norm_half, z_t_raw / np.sqrt(chi_t / df_t)])
        Z_all = np.vstack([Z_half, -Z_half])
        M = int(Z_all.shape[0])

        r2 = np.sum(Z_all ** 2, axis=1)
        lp_n = -0.5 * r2 - 0.5 * dim_h * _LOG_2PI
        lp_t = (
            math.lgamma(0.5 * (df_t + dim_h)) - math.lgamma(0.5 * df_t)
            - 0.5 * dim_h * math.log(df_t * math.pi)
            - 0.5 * (df_t + dim_h) * np.log1p(r2 / df_t)
        )
        log_q_h = np.logaddexp(math.log(w_mix_norm) + lp_n, math.log(w_mix_t) + lp_t) - log_det_Sprop

        H_nodes = h_hat[None, :] + Z_all @ S_prop.T
        log_posts = np.zeros(M, dtype=np.float64)
        u_stars = np.zeros((M, int(q_u)), dtype=np.float64)
        factors = []
        for m in range(M):
            lp_m, u_m, fac_m, ok_m = eval_node(H_nodes[m], 100)
            if not ok_m:
                inner_failures += 1
            log_posts[m] = lp_m
            u_stars[m] = u_m
            factors.append(fac_m)
        weights, pareto_k, log_ev = psis_smooth_log_weights(log_posts - log_q_h)
        if pareto_k is not None and pareto_k > float(k_stop):
            suffix = f" {k_stop_hint}" if k_stop_hint else ""
            raise RuntimeError(
                f"PSIS Pareto k_hat = {pareto_k:.3f} exceeds hard stop k_stop = {k_stop:.2f}.{suffix}"
            )

    S = int(S_draws)
    if use_method == "aghq":
        # p(h | y) = N(z; 0, I) exp(r(z)): the rule already evaluated r at its nodes, so
        # draw z from the normal and reweight by the interpolated r (nodes are not draws).
        r_nodes = log_posts - log_phi_h
        z_all = rng.standard_normal((20 * S, dim_h))
        r_all = np.clip(_lagrange_weights(z_all, n_pt) @ r_nodes, r_nodes.min(), r_nodes.max())
        p_z = np.exp(r_all - r_all.max())
        z_s = z_all[rng.choice(len(z_all), size=S, replace=True, p=p_z / p_z.sum())]
        draws_h = h_hat[None, :] + z_s @ S_h.T
        u_means = _lagrange_weights(z_s, n_pt) @ u_stars
        idx_s = np.argmin(((z_s[:, None, :] - Z_h[None, :, :]) ** 2).sum(axis=2), axis=1)
    else:
        idx_s = rng.choice(M, size=S, replace=True, p=weights)
        draws_h = H_nodes[idx_s]
        u_means = u_stars[idx_s]
    draws_u = np.zeros((S, int(q_u)), dtype=np.float64)
    for m in np.unique(idx_s):
        rows_m = np.where(idx_s == m)[0]
        draws_u[rows_m] = u_means[rows_m] + sample_node(factors[m], np.zeros(int(q_u)), len(rows_m), rng)

    return {
        "draws_u": draws_u,
        "draws_h": draws_h,
        "log_evidence": float(log_ev),
        "outer_method": use_method,
        "outer_nodes": int(M),
        "pareto_k_h": pareto_k,
        "inner_failures": int(inner_failures),
    }
