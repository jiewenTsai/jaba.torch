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
import torch
import torch.distributions as td
from torch.distributions import constraints
import torch.nn.functional as F

MIN_TORCH_VERSION: Tuple[int, int] = (2, 0)
_LOG_2PI = math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)

_USE_COMPILED_KERNELS: bool = False
_COMPILED_OUTCOMES = {("bernoulli", "logit"), ("bern", "logit"), ("normal", "identity"), ("poisson", "log"), ("pois", "log")}
_COMPILED_OUTCOME_CACHE: Dict[Callable[..., torch.Tensor], Callable[..., torch.Tensor]] = {}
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
    device: Optional[torch.device] = None,
) -> bool:
    """
    Resolve compile='auto' | 'on' | 'off' | bool into a boolean.
    'auto' activates torch.compile on CUDA or large-scale workloads (n_obs >= 50,000)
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
        return bool(is_cuda or (int(n_obs) >= 50_000))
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
BIJECTOR_FACTS: Dict[str, Tuple[Callable[[Tuple[int, ...]], int], bool]] = {}  # size, elementwise
PRIOR_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}
PRIOR_FACTS: Dict[str, Tuple[Optional[int], bool]] = {}  # location, elementwise
OUTCOME_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}
OUTCOME_LINKS: Dict[str, Optional[Tuple[str, ...]]] = {}


def register_bijector(*names: str, size: Callable[[Tuple[int, ...]], int] = math.prod, elementwise: bool = False):
    """Register a custom unconstrained -> natural PyTorch bijector: fn(unc, shp, p_args) -> (nat, log_jac, aux_chol).

    `size(shp)` is how many unconstrained numbers a variable of shape `shp` has: one for each element, unless it says otherwise.
    `elementwise=True` says that each element moves alone: then some of them can be fixed, and the curvature stays sparse."""
    def _dec(fn: Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]):
        for nm in names:
            BIJECTOR_REGISTRY[nm], BIJECTOR_FACTS[nm] = fn, (size, elementwise)
        return fn
    return _dec


def register_prior(*names: str, location: Optional[int] = None, elementwise: bool = False):
    """Register a custom prior log-density: fn(x, nat, log_jac, args, aux_chol) -> scalar Tensor.

    `location` is the position in `args` of the argument that only moves the density (None: it has none); a parameter read by
    any other argument is an unknown scale or shape. `elementwise=True` says that the elements of x are independent given the
    arguments, which keeps the curvature sparse."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            PRIOR_REGISTRY[nm], PRIOR_FACTS[nm] = fn, (location, elementwise)
        return fn
    return _dec


def register_outcome(*names: str, links: Optional[Tuple[str, ...]] = None):
    """Register a custom outcome log-likelihood: fn(y, eta, valid_mask, link, extra) -> elementwise Tensor. `links` are the links
    that it knows; another one stops."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            OUTCOME_REGISTRY[nm], OUTCOME_LINKS[nm] = fn, links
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
    """The product rule: nodes [n^d, d], the last axis moving first, and log weights."""
    z, log_w = gh_rule_standard_normal(n)
    at = np.indices((n,) * d).reshape(d, -1)
    return z[at].T, log_w[at].sum(axis=0)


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


def corr_cholesky_from_unc(unc: torch.Tensor, D: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """unc [D(D-1)/2] -> (R = L L^T, L, log|det dL/dunc|)."""
    if D < 2:
        one = torch.ones((D, D), dtype=torch.float64, device=unc.device)
        return one, one, unc.new_zeros(())
    tr = td.CorrCholeskyTransform()
    L = tr(unc)
    return L @ L.T, L, tr.log_abs_det_jacobian(unc, L)


def cov_cholesky_from_unc(unc: torch.Tensor, D: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map unc [D + D(D-1)/2] -> (Phi = L L^T, L, log|det dPhi/dunc|)."""
    log_diag = torch.clamp(unc[:D], -10.0, 10.0)
    below = tuple(torch.tril_indices(D, D, -1, device=unc.device))
    L = torch.diag(torch.exp(log_diag)).index_put(below, unc[D:])
    weights = torch.arange(D + 1, 1, -1, dtype=torch.float64, device=unc.device)
    return L @ L.T, L, float(D) * math.log(2.0) + (weights * log_diag).sum()


def ordered_transform(x: torch.Tensor, axis_1based: int, positive: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Increasing numbers along an axis (counted from 1): the first as it is, or its exp when `positive`, and then the log gaps."""
    ax = max(0, int(axis_1based) - 1)
    if x.ndim == 0 or ax >= x.ndim:
        return (torch.exp(x), x.sum()) if positive else (x, torch.zeros_like(x.sum()))
    first, gaps = x.split([1, x.shape[ax] - 1], dim=ax)
    gaps = torch.clamp(gaps, -12.0, 12.0)
    steps = torch.cat([torch.exp(first) if positive else first, torch.exp(gaps)], dim=ax)
    return torch.cumsum(steps, dim=ax), gaps.sum() + (first.sum() if positive else 0.0)


def _bij_elementwise(transform: Any) -> Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """Each element alone, by a transform of torch, or by a function that makes one from the arguments of the prior."""
    def fn(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
        t = transform if isinstance(transform, td.Transform) else transform(*p_args)
        nat = t(unc)
        return reshape_fortran(nat, shp), t.log_abs_det_jacobian(unc, nat).sum(), None
    return fn


# A new transform of this kind is one line with torch's transform. (biject_to(constraints.positive) is exp() too, with a step
# "times 1, plus 0" that changes the last digit of a gradient.)
for _names, _transform in [
    ("identity", td.identity_transform), ("log positive", td.ExpTransform()),
    ("interval", lambda lo=0.0, hi=1.0, *_: td.biject_to(constraints.interval(lo, hi))),
]:
    register_bijector(*_names.split(), elementwise=True)(_bij_elementwise(_transform))


@register_bijector("logit", "unit_interval", elementwise=True)
def _bij_logit(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    # The same function as td.SigmoidTransform(). It stays here for the order of its two lines: with the value first, the
    # last digit of a gradient differs, and the stored fit 3pl_400x10 moves by 5.5e-10 in its log evidence.
    lj = (-F.softplus(-unc) - F.softplus(unc)).sum()
    return reshape_fortran(torch.sigmoid(unc), shp), lj, None


@register_bijector("simplex", size=lambda shp: max(1, math.prod(shp) - math.prod(shp[:-1])))
def _bij_simplex(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    """One probability vector, or one in each row: the last element of a row is the reference."""
    z = reshape_fortran(unc, (*shp[:-1], shp[-1] - 1)) if len(shp) > 1 else unc
    log_pi = F.log_softmax(torch.cat([z, torch.zeros_like(z[..., :1])], dim=-1), dim=-1)
    return torch.exp(log_pi), log_pi.sum(), None


def _n_pairs(shp: Tuple[int, ...]) -> int:
    return math.comb((*shp, 1)[0], 2)


@register_bijector("corr", size=_n_pairs)
def _bij_corr(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    R, L, lj = corr_cholesky_from_unc(unc, shp[0])
    return R, lj, L


@register_bijector("corr_cholesky", size=_n_pairs)
def _bij_corr_chol(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    _, L, lj = corr_cholesky_from_unc(unc, shp[0])
    return L, lj, L


@register_bijector("cov", size=lambda shp: _n_pairs(shp) + (*shp, 1)[0])
def _bij_cov(unc: torch.Tensor, shp: Tuple[int, ...], p_args: List[torch.Tensor]):
    Phi, L, lj = cov_cholesky_from_unc(unc, shp[0])
    return Phi, lj, L


def bijector_of(name: str) -> Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """The transform registered under a name."""
    if name not in BIJECTOR_REGISTRY:
        raise ValueError(
            f"There is no transform '{name}'. Write one: @register_bijector(\"{name}\") (see EXTENDING.md). "
            f"There are: {', '.join(sorted(BIJECTOR_REGISTRY))}."
        )
    return BIJECTOR_REGISTRY[name]


def bijector_facts(name: str) -> Tuple[Callable[[Tuple[int, ...]], int], bool]:
    """(size, elementwise) as registered; a transform put into the dictionary by hand has the defaults of the decorator."""
    bijector_of(name)
    return BIJECTOR_FACTS.get(name, (math.prod, False))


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
        if not bijector_facts(bij)[1]:
            raise ValueError(f"fix() is not supported with structured bijector '{bij}'")
        free_nat, lj, _ = bijector_of(bij)(unc, (int(free_mask.sum()),), p_args)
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
        if bij in ("identity", "log", "positive"):
            return (*ordered_transform(reshape_fortran(unc, shp), int(ord_ax), positive=bij != "identity"), None, None)
        raise ValueError(f"ordered_axis is not supported with bijector '{bij}'")

    return (*bijector_of(bij)(unc, shp, p_args), None)


# --- Built-in Prior Registry ---
# The densities are those of torch.distributions; `x` is always inside the support, so its checks are off.

def _torch_prior(make: Callable[..., td.Distribution], names: Tuple[str, ...], default: Tuple[float, ...]) -> Callable[..., torch.Tensor]:
    """A prior from a torch distribution. `names` are torch's names in our order; `default` fills what the model left out."""
    def lp(x, nat, log_jac, args, aux_chol):
        full = list(args) + [x.new_tensor(v) for v in default[len(args):]]
        return make(**dict(zip(names, full)), validate_args=False).log_prob(x).sum() + log_jac
    return lp


# A new prior with independent elements is one line here (and its arguments in jaba.graph). torch calls the argument that
# only moves a density `loc`.
_LOC_SCALE = ("loc", "scale")
TORCH_PRIORS = {
    "normal": (td.Normal, _LOC_SCALE, (0.0, 1.0)),
    "lognormal": (td.LogNormal, _LOC_SCALE, (0.0, 1.0)),
    "half_normal": (td.HalfNormal, ("scale",), (1.0,)),
    "gamma": (td.Gamma, ("concentration", "rate"), (2.0, 2.0)),
    "inv_gamma": (td.InverseGamma, ("concentration", "rate"), (2.0, 1.0)),
    "exponential": (td.Exponential, ("rate",), (1.0,)),
    "student_t": (td.StudentT, ("df", "loc", "scale"), (3.0, 0.0, 1.0)),
    "t": (td.StudentT, ("df", "loc", "scale"), (3.0, 0.0, 1.0)),
    "weibull": (td.Weibull, ("concentration", "scale"), (2.0, 1.0)),
    "beta": (td.Beta, ("concentration1", "concentration0"), (2.0, 2.0)),
}
for _name, _row in TORCH_PRIORS.items():
    register_prior(_name, location=_row[1].index("loc") if "loc" in _row[1] else None, elementwise=True)(_torch_prior(*_row))


@register_prior("logistic", location=0, elementwise=True)
def _prior_logistic(x, nat, log_jac, args, aux_chol):
    """The logit of a uniform number, moved and scaled."""
    unit = td.Uniform(torch.zeros_like(args[0]), torch.ones_like(args[0]), validate_args=False)
    steps = [td.SigmoidTransform().inv, td.AffineTransform(args[0], args[1])]
    return td.TransformedDistribution(unit, steps, validate_args=False).log_prob(x).sum() + log_jac


@register_prior("pc_sd", elementwise=True)
def _prior_pc_sd(x, nat, log_jac, args, aux_chol):
    """P(sd > u) = alpha (Simpson et al., 2017)."""
    return td.Exponential(-torch.log(args[1]) / args[0], validate_args=False).log_prob(x).sum() + log_jac


@register_prior("pc_prec", elementwise=True)
def _prior_pc_prec(x, nat, log_jac, args, aux_chol):
    """The same prior for a precision x = sd^-2."""
    return _prior_pc_sd(x**-0.5, nat, log_jac, args, aux_chol) - (1.5 * torch.log(x) + math.log(2.0)).sum()


@register_prior("normal_above_0", elementwise=True)
def _prior_normal_above_0(x, nat, log_jac, args, aux_chol):
    """normal(mean, sd, lower = 0): the mass above 0 depends on the arguments."""
    lp = td.Normal(args[0], args[1], validate_args=False).log_prob(x) - torch.special.log_ndtr(args[0] / args[1])
    return lp.sum() + log_jac


@register_prior("random_walk")
def _prior_random_walk(x, nat, log_jac, args, aux_chol):
    """x[1] ~ N(0, init_sigma), x[t] ~ N(x[t - 1], sigma)."""
    sd = torch.cat([args[1].reshape(1), args[0].reshape(-1).expand(len(x) - 1)])
    return td.Normal(0.0, sd, validate_args=False).log_prob(torch.diff(x, prepend=x.new_zeros(1))).sum() + log_jac


@register_prior("ar1")
def _prior_ar1(x, nat, log_jac, args, aux_chol):
    """x[1] ~ N(0, sigma / sqrt(1 - rho^2)), x[t] ~ N(rho x[t - 1], sigma)."""
    rho, sd = args
    first = td.Normal(0.0, sd / torch.sqrt(1.0 - rho**2), validate_args=False).log_prob(x[0])
    return first + td.Normal(rho * x[:-1], sd, validate_args=False).log_prob(x[1:]).sum() + log_jac


@register_prior("multi_normal", "multi_normal_sd", location=0)
def _prior_multi_normal(x, nat, log_jac, args, aux_chol):
    """Each row of x: N(mean, cov), or with (mean, sd, corr)."""
    x = nat.reshape(-1, nat.shape[-1])
    d = x.shape[1]
    L = torch.linalg.cholesky(args[1] if len(args) == 2 else args[2])
    L = L if len(args) == 2 else args[1].reshape(-1).expand(d).unsqueeze(1) * L
    mean = args[0] if args[0].ndim < 2 else args[0].reshape(-1, d)
    return td.MultivariateNormal(mean.expand(x.shape), scale_tril=L, validate_args=False).log_prob(x).sum() + log_jac


@register_prior("half_t", elementwise=True)
def _prior_half_t(x, nat, log_jac, args, aux_chol):
    df, sd = list(args) + [x.new_tensor(v) for v in (3.0, 1.0)[len(args):]]
    return (td.StudentT(df, 0.0, sd, validate_args=False).log_prob(x) + math.log(2.0)).sum() + log_jac


@register_prior("half_t_var", elementwise=True)
def _prior_half_t_var(x, nat, log_jac, args, aux_chol):
    """The variance of a half-t standard deviation: the square of a half-t number."""
    df, sd = list(args) + [x.new_tensor(v) for v in (3.0, 1.0)[len(args):]]
    square = td.TransformedDistribution(td.StudentT(df, 0.0, sd, validate_args=False), td.PowerTransform(2.0), validate_args=False)
    return (square.log_prob(x) + math.log(2.0)).sum() + log_jac


@register_prior("uniform", elementwise=True)
def _prior_uniform(x, nat, log_jac, args, aux_chol):
    lo, hi = list(args) + [x.new_tensor(v) for v in (0.0, 1.0)[len(args):]]
    return -torch.log(hi - lo).expand(x.shape).sum() + log_jac


@register_prior("dirichlet")
def _prior_dirichlet(x, nat, log_jac, args, aux_chol):
    p = nat.reshape(-1, nat.shape[-1]).clamp(1e-15, 1.0)  # one row for each vector
    return td.Dirichlet(args[0].reshape(-1).expand(p.shape), validate_args=False).log_prob(p).sum() + log_jac


@register_prior("lkj_corr", "lkj", "lkj_corr_cholesky")
def _prior_lkj(x, nat, log_jac, args, aux_chol):
    L = aux_chol if aux_chol is not None else torch.linalg.cholesky(nat)
    return td.LKJCholesky(L.shape[0], args[0] if args else 1.0).log_prob(L) + log_jac


@register_prior("inv_wishart")
def _prior_inv_wishart(x, nat, log_jac, args, aux_chol):
    """Phi ~ inverse Wishart(nu, Psi) is Phi^-1 ~ Wishart(nu, Psi^-1), with the Jacobian |Phi|^-(d+1)."""
    nu, Psi = args[0], args[1]
    L = aux_chol if aux_chol is not None else torch.linalg.cholesky(nat)
    d = L.shape[0]
    if Psi.ndim == 0:
        Psi = Psi * torch.eye(d, dtype=torch.float64, device=nat.device)
    prec = td.Wishart(nu, precision_matrix=Psi, validate_args=False).log_prob(torch.cholesky_solve(torch.eye(L.shape[-1], dtype=L.dtype, device=L.device), L))
    return prec - 2.0 * (d + 1) * torch.log(torch.diagonal(L)).sum() + log_jac


@register_prior("flat", "half_flat", elementwise=True)
def _prior_flat(x, nat, log_jac, args, aux_chol):
    return log_jac


def prior_of(dist: str) -> Callable[..., torch.Tensor]:
    """The density registered under a name."""
    if dist not in PRIOR_REGISTRY:
        raise ValueError(
            f"There is no prior '{dist}'. Write a density for it: @register_prior(\"{dist}\") (see EXTENDING.md). "
            f"There are: {', '.join(sorted(PRIOR_REGISTRY))}."
        )
    return PRIOR_REGISTRY[dist]


def prior_facts(dist: str) -> Tuple[Optional[int], bool]:
    """(location, elementwise) as registered; a density put into the dictionary by hand has the defaults of the decorator."""
    prior_of(dist)
    return PRIOR_FACTS.get(dist, (None, False))


def log_prior_block(
    nat: torch.Tensor,
    log_jac: torch.Tensor,
    dist: str,
    args: List[torch.Tensor],
    aux_chol: Optional[torch.Tensor] = None,
    free_nat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return prior_of(dist)(free_nat if free_nat is not None else nat, nat, log_jac, args, aux_chol)


# --- Public Log-Likelihood Helpers & Outcome Registry ---
# torch has the exponential families; the ordinal and the 3PL / 4PL models below are ours.

def bernoulli_logit_loglik(y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    return F.logsigmoid((2.0 * y.to(torch.float64) - 1.0) * eta)  # y is 0 or 1; can be differentiated any number of times


def normal_loglik(y: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return td.Normal(mu, torch.clamp(sd, min=1e-12), validate_args=False).log_prob(y.to(torch.float64))


def poisson_log_loglik(y: torch.Tensor, log_rate: torch.Tensor) -> torch.Tensor:
    y = y.to(torch.float64)
    return y * log_rate - torch.exp(torch.clamp(log_rate, max=30.0)) - torch.lgamma(y + 1.0)


def neg_binomial_log_loglik(y: torch.Tensor, log_mu: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    phi = torch.clamp(phi, min=1e-8)
    return td.NegativeBinomial(phi, logits=log_mu - torch.log(phi), validate_args=False).log_prob(y.to(torch.float64))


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


def _fill(x: torch.Tensor, valid_mask: torch.Tensor, value: float) -> torch.Tensor:
    """`x` with a harmless value where the response is missing: a NaN there would spoil the gradient."""
    x = x.to(torch.float64)
    return torch.where(valid_mask, x, x.new_tensor(value))


@register_outcome("bernoulli", "bern", links=("prob", "identity", "logit", "probit", "cloglog"))
def _out_bernoulli(y, eta, valid_mask, link, extra):
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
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
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
    g_s = torch.clamp(_fill(extra["g"], valid_mask, 0.2), 1e-12, 1.0 - 1e-12)
    log_1mg = torch.log1p(-g_s)
    log_p1 = torch.logaddexp(torch.log(g_s), log_1mg - F.softplus(-eta_s))
    log_p0 = log_1mg - F.softplus(eta_s)
    return y_s * log_p1 + (1.0 - y_s) * log_p0


@register_outcome("bernoulli_4pl")
def _out_4pl(y, eta, valid_mask, link, extra):
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
    g_s = torch.clamp(_fill(extra["g"], valid_mask, 0.2), 1e-12, 1.0 - 1e-12)
    u_s = torch.clamp(_fill(extra["u"], valid_mask, 0.9), 1e-12, 1.0 - 1e-12)
    p = torch.clamp(g_s + (u_s - g_s) * torch.sigmoid(eta_s), 1e-12, 1.0 - 1e-12)
    return y_s * torch.log(p) + (1.0 - y_s) * torch.log1p(-p)


@register_outcome("normal")
def _out_normal(y, eta, valid_mask, link, extra):
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
    sd_s = torch.clamp(_fill(extra["sd"], valid_mask, 1.0), min=1e-12)
    return normal_loglik(y_s, eta_s, sd_s)


@register_outcome("lognormal")
def _out_lognormal(y, eta, valid_mask, link, extra):
    sd = torch.clamp(_fill(extra["sd"], valid_mask, 1.0), min=1e-12)
    return td.LogNormal(_fill(eta, valid_mask, 0.0), sd, validate_args=False).log_prob(torch.clamp(_fill(y, valid_mask, 1.0), min=1e-15))


@register_outcome("poisson", links=("identity", "log"))
def _out_poisson(y, eta, valid_mask, link, extra):
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
    log_lam = eta_s if link == "log" else torch.log(torch.clamp(eta_s, min=1e-12))
    return poisson_log_loglik(y_s, log_lam)


@register_outcome("negative_binomial", "neg_binomial", links=("identity", "log"))
def _out_neg_binomial(y, eta, valid_mask, link, extra):
    y_s = _fill(y, valid_mask, 0.0)
    eta_s = _fill(eta, valid_mask, 0.0)
    log_mu = eta_s if link == "log" else torch.log(torch.clamp(eta_s, min=1e-12))
    phi_raw = extra.get("phi", extra.get("size"))
    phi_s = torch.clamp(_fill(phi_raw, valid_mask, 1.0), min=1e-8)
    return neg_binomial_log_loglik(y_s, log_mu, phi_s)


@register_outcome("ordered_logistic", "ordlogit")
def _out_ordlogit(y, eta, valid_mask, link, extra):
    eta_s = _fill(eta, valid_mask, 0.0)
    y_safe = _fill(y, valid_mask, 1.0)
    return ordered_logistic_loglik(y_safe, eta_s, extra["cut"])


@register_outcome("ordered_probit", "ordprobit")
def _out_ordprobit(y, eta, valid_mask, link, extra):
    eta_s = _fill(eta, valid_mask, 0.0)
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
    y_idx = torch.clamp(_fill(y, valid_mask, 1.0).long() - 1, 0, K_m1)
    return torch.gather(log_probs, dim=-1, index=y_idx.expand(log_probs.shape[:-1]).unsqueeze(-1)).squeeze(-1)


@register_outcome("partial_credit", "pcm", "gpcm")
def _out_pcm(y, eta, valid_mask, link, extra):
    eta_s = _fill(eta, valid_mask, 0.0)
    y_safe = _fill(y, valid_mask, 1.0)
    disc_t = extra.get("disc")
    if disc_t is not None:
        if disc_t.ndim == eta_s.ndim + 1:
            disc_s = torch.where(valid_mask.unsqueeze(-1), disc_t, torch.ones_like(disc_t))
        else:
            disc_s = _fill(disc_t, valid_mask, 1.0)
    else:
        disc_s = None
    return partial_credit_loglik(y_safe, eta_s, extra["cut"], disc=disc_s)


@register_outcome("categorical", "cat", links=("prob", "identity", "logit"))
def _out_cat(y, eta, valid_mask, link, extra):
    log_probs = F.log_softmax(eta if link == "logit" else torch.log(torch.clamp(eta, min=1e-15)), dim=-1)  # p is divided by its sum
    K_m1 = log_probs.shape[-1] - 1
    y_idx = torch.clamp(_fill(y, valid_mask, 1.0).long() - 1, 0, K_m1)
    prefix = torch.broadcast_shapes(y_idx.shape, log_probs.shape[:-1])
    lp_b = log_probs.expand(*prefix, log_probs.shape[-1])
    return torch.gather(lp_b, dim=-1, index=y_idx.expand(prefix).unsqueeze(-1)).squeeze(-1)


@register_outcome("binomial", "binom", links=("prob", "identity", "logit"))
def _out_binomial(y, eta, valid_mask, link, extra):
    eta_s = _fill(eta, valid_mask, 0.0)
    size = torch.clamp(_fill(extra["size"], valid_mask, 1.0), min=1.0)
    p = dict(logits=eta_s) if link == "logit" else dict(probs=torch.clamp(eta_s, 1e-12, 1.0 - 1e-12))
    return td.Binomial(size, **p, validate_args=False).log_prob(_fill(y, valid_mask, 0.0))


@register_outcome("exponential", "exp")
def _out_exponential(y, eta, valid_mask, link, extra):
    y_pos = torch.clamp(_fill(y, valid_mask, 1.0), min=1e-15)
    eta_s = _fill(eta, valid_mask, 0.0)
    if link == "log":
        return eta_s - torch.exp(torch.clamp(eta_s, max=30.0)) * y_pos
    rate = torch.clamp(eta_s, min=1e-12)
    return torch.log(rate) - rate * y_pos


@register_outcome("gamma")
def _out_gamma(y, eta, valid_mask, link, extra):
    """Shape and mean; the mean is exp(eta) or eta, unless the model states the rate."""
    eta_s = _fill(eta, valid_mask, 0.0)
    shape = torch.clamp(_fill(extra["shape"], valid_mask, 1.0), min=1e-8)
    if link == "log":
        rate = shape * torch.exp(torch.clamp(-eta_s, max=30.0))
    else:
        rate = torch.clamp(extra["rate"] if "rate" in extra else shape / torch.clamp(eta_s, min=1e-12), min=1e-12)
    return td.Gamma(shape, rate, validate_args=False).log_prob(torch.clamp(_fill(y, valid_mask, 1.0), min=1e-15))


@register_outcome("beta")
def _out_beta(y, eta, valid_mask, link, extra):
    eta_s = _fill(eta, valid_mask, 0.0)
    phi = torch.clamp(_fill(extra["phi"], valid_mask, 2.0), min=1e-6)
    mu = torch.sigmoid(eta_s) if link == "logit" else torch.clamp(eta_s, 1e-12, 1.0 - 1e-12)
    a, b = torch.clamp(mu * phi, min=1e-8), torch.clamp((1.0 - mu) * phi, min=1e-8)
    return td.Beta(a, b, validate_args=False).log_prob(torch.clamp(_fill(y, valid_mask, 0.5), 1e-12, 1.0 - 1e-12))


@register_outcome("student_t", "t")
def _out_student_t(y, eta, valid_mask, link, extra):
    df = torch.clamp(_fill(extra["df"], valid_mask, 3.0), min=1e-4)
    sd = torch.clamp(_fill(extra["sd"], valid_mask, 1.0), min=1e-12)
    return td.StudentT(df, _fill(eta, valid_mask, 0.0), sd, validate_args=False).log_prob(_fill(y, valid_mask, 0.0))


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
        raise ValueError(
            f"There is no outcome '{dist}'. Write a log-likelihood for it: @register_outcome(\"{dist}\") (see EXTENDING.md). "
            f"There are: {', '.join(sorted(OUTCOME_REGISTRY))}."
        )
    if OUTCOME_LINKS.get(dist) and link not in OUTCOME_LINKS[dist]:
        raise ValueError(f"The outcome '{dist}' has no link '{link}'. It has: {', '.join(OUTCOME_LINKS[dist])}.")
    fn = OUTCOME_REGISTRY[dist]
    if _USE_COMPILED_KERNELS and _COMPILE_RUNTIME_OK is not False and (dist, link) in _COMPILED_OUTCOMES:
        try:
            if fn not in _COMPILED_OUTCOME_CACHE:
                _COMPILED_OUTCOME_CACHE[fn] = torch.compile(fn, dynamic=True)
            return _COMPILED_OUTCOME_CACHE[fn](y, eta, valid_mask, link, extra) * valid_mask.to(torch.float64)
        except Exception:
            _COMPILE_RUNTIME_OK = False
    return fn(y, eta, valid_mask, link, extra) * valid_mask.to(torch.float64)



