"""
Variational inference: `iwvi`, and the parts that plugins use (`plugin.py` exports them).

A fit has two choices. The bound of one unit is the integrator: `_node_elbo()` and `_iw_bound()` on nodes with weights
(quadrature or Monte Carlo), or `elbo_1d_gh()` when the predictor is linear in the latents. The optimizer is Adam or
L-BFGS-B. The rest is the same for every fit and is in `_Variational`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import optimize

from .ast_eval import ast_linear_in, ast_names
from .marginal import Units
from .ops import _LOG_2PI, compiled_kernels, gh_grid_nd, maybe_compile, outcome_loglik_safe
from .sparse_hess import (
    from_groups,
    grad_rows,
    group_seeds,
    Coloring,
    distance2_coloring,
    rcm_cholesky,
    sample_from_rcm_cholesky,
    solve_from_rcm_cholesky,
    unit_hessian,
)

if TYPE_CHECKING:
    from .engine import FitResult, GLLVAMPyTorchEngine


def require_joint_mode(method: str, unknown_scale_vars: List[str]) -> None:
    """These solvers maximise over (u, h) jointly; that needs a bounded joint density."""
    if unknown_scale_vars:
        v = unknown_scale_vars[0]
        raise ValueError(
            f"{method}(): the prior of `{v}` has an unknown scale, so the joint density of `{v}` and its scale is "
            f"unbounded and has no mode. `{v}` must be integrated out: use parameters = 'normal' (d_theta <= 3) or jaba.rcpp::gibbs()."
        )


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


def _conditional_coloring(eng: GLLVAMPyTorchEngine) -> Coloring:
    """Groups of columns of the Hessian of `u` at fixed z.

    There two parameters meet only when one response or one prior reads both, so the items do not meet and share a group.
    """
    if eng.q_u == 0:
        return eng.coloring
    flat = eng._response_reads().reshape(eng.q_u, -1).to(torch.float32)
    return distance2_coloring(((flat @ flat.T) > 0).cpu().numpy() | eng._prior_links())


def phi_dim(d_theta: int, full_cov: bool = True) -> int:
    """Number of variational parameters per unit: mu (d), log_sd (d), optional lower-tri L."""
    if full_cov and d_theta > 1:
        return 2 * d_theta + (d_theta * (d_theta - 1)) // 2
    return 2 * d_theta


_TRIL_IDX_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}


def unpack_variational(
    phi_t: torch.Tensor,
    d_theta: int,
    full_cov: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack [B, r] variational parameters into (mu_z [B, d], log_sd_z [B, d], L_z [B, d, d])."""
    B = phi_t.shape[0]
    mu_z = phi_t[:, :d_theta]
    lsd_z = torch.clamp(phi_t[:, d_theta : 2 * d_theta], -15.0, 8.0)  # keeps exp() finite in a line search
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


def _is_eta_affine_in_theta(eng: GLLVAMPyTorchEngine) -> bool:
    """Is every predictor linear in the continuous latents? From the expressions; the 1D quadrature of the ELBO needs it."""
    z = {str(sc["var"]) for sc in eng.l1_cont}
    linear = [ov["eta_ast"] for ov in eng.outcomes] + [sc["mean_ast"] for sc in eng.l1_cont]
    free = [a for ov in eng.outcomes for a in (ov.get("extra_asts") or {}).values()]
    free += [sc[k] for sc in eng.l1_cont for k in ("sd_ast", "cov_ast", "corr_ast") if sc.get(k) is not None]
    return all(ast_linear_in(a, z) for a in linear) and not any(ast_names(a) & z for a in free)


def gh_1d(points: int = 15, device: Any = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return 1D standard-normal Gauss-Hermite nodes and weights summing to 1."""
    x_1d, lw_1d = gh_grid_nd(1, max(3, int(points)))
    return (
        torch.as_tensor(x_1d[:, 0], dtype=torch.float64, device=device),
        torch.as_tensor(np.exp(lw_1d), dtype=torch.float64, device=device),
    )


def kl_neg_gaussian(mu_z: torch.Tensor, log_sd_z: torch.Tensor, L_z: torch.Tensor) -> torch.Tensor:
    """Exact closed-form -KL(N(mu_z, L_z L_z^T) || N(0, I)) per unit (shape [B])."""
    d = float(mu_z.shape[1])
    return 0.5 * (d - (mu_z ** 2).sum(dim=1) - (L_z ** 2).sum(dim=(1, 2))) + log_sd_z.sum(dim=1)


def _axis_points(mu_z: torch.Tensor, L_z: torch.Tensor) -> torch.Tensor:
    """[B, 1 + d, d]: mu, and mu plus each column of L. A linear function on them gives its mean and its sd."""
    ends = mu_z.unsqueeze(1) + L_z.transpose(1, 2)
    return torch.cat([mu_z.unsqueeze(1), ends], dim=1)


def _eta_moments(
    eng: GLLVAMPyTorchEngine,
    ov: Dict[str, Any],
    l1_tensors: Dict[str, torch.Tensor],
    param_env: Dict[str, torch.Tensor],
    unit_idx: Any = None,
    cols: slice = slice(None),
) -> Dict[str, Any]:
    """Mean and variance of a linear predictor over q(z), for the units `unit_idx` and the responses `cols`."""
    pk = eng.outcome_packs[ov["name"]]
    env = {**{k: v for k, v in param_env.items() if k not in pk["env"]}, **pk["env"]}
    mask = pk["mask"]
    if unit_idx is not None:
        env = {
            k: v[unit_idx][:, :, cols] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == eng.n_units else v
            for k, v in env.items()
        }
        mask = mask[unit_idx][:, :, cols]
    B = next(iter(l1_tensors.values())).shape[0]
    eta, extra = eng._eval_outcome_asts(pk, env, l1_tensors, B)  # [B, 1 + d, R]
    eta_mean = eta[:, 0:1, :]
    eta_var = ((eta[:, 1:, :] - eta_mean) ** 2).sum(dim=1, keepdim=True)
    return {
        "ov": ov, "y": env[ov["name"]], "mask": mask, "eta_mean": eta_mean, "eta_var": eta_var,
        "eta_sd": torch.sqrt(eta_var + 1e-16), "extra": extra,
    }


def _expected_loglik(m: Dict[str, Any], gh_x: torch.Tensor, gh_w: torch.Tensor) -> torch.Tensor:
    """E_q[log p(y_i | eta_i)] for each unit, with eta normal, from the output of `_eta_moments()`."""
    eta = m["eta_mean"] + m["eta_sd"] * gh_x.view(1, -1, 1)  # [B, nodes, R]
    ll = outcome_loglik_safe(m["y"], eta, m["mask"], m["ov"]["dist"], m["ov"]["link"], m["extra"])
    return (ll * gh_w.view(1, -1, 1)).sum(dim=1).sum(dim=1)


def linear_predictor_moments(
    eng: GLLVAMPyTorchEngine,
    mu_z: torch.Tensor,
    L_z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    unit_idx: Any = None,
) -> List[Dict[str, Any]]:
    """
    Exact Gaussian moments of every linear predictor (eta_mean, eta_var and eta_sd, each [B, 1, R]), with its y, mask and
    extra parameters. For custom variational bounds (e.g. Jaakkola-Jordan GVEM) or 1D quadrature.
    """
    l1_tensors = eng._build_l1_cont_tensors(_axis_points(mu_z, L_z), param_env, unit_idx=unit_idx)
    return [_eta_moments(eng, ov, l1_tensors, param_env, unit_idx) for ov in eng.outcomes]


def elbo_1d_gh(
    eng: GLLVAMPyTorchEngine,
    mu_z: torch.Tensor,
    log_sd_z: torch.Tensor,
    L_z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    gh_x: torch.Tensor,
    gh_w: torch.Tensor,
    unit_idx: Any = None,
) -> torch.Tensor:
    """
    Gaussian ELBO of each unit (shape [B]) for predictors that are linear in the latents: every response then needs only a
    one-dimensional normal integral, whatever d_theta is.
    """
    moments = linear_predictor_moments(eng, mu_z, L_z, param_env, unit_idx)
    return sum(_expected_loglik(m, gh_x, gh_w) for m in moments) + kl_neg_gaussian(mu_z, log_sd_z, L_z)


# The bound of each unit [B]. `nodes(unit_idx, B)` gives the standard-normal nodes, [K, d] or one set for each unit
# [B, K, d], and their log weights [K]; they move to z = mu + L eps.

def _at_nodes(eng, nodes, param_env, mu, L, unit_idx) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The nodes z [B, K, d], log p(y, z) [B, K], and what `nodes()` gave."""
    eps, log_w = nodes(unit_idx, mu.shape[0])
    z = mu.unsqueeze(1) + torch.einsum("nij,nkj->nki" if eps.dim() == 3 else "nij,kj->nki", L, eps)
    return z, eng._unit_log_joint_cont(z, param_env, unit_idx=unit_idx), eps, log_w


def _node_elbo(eng, nodes, param_env, mu, log_sd, L, unit_idx=None) -> torch.Tensor:
    """E_q[log p(y, z)] + entropy of q."""
    _, log_joint, _, log_w = _at_nodes(eng, nodes, param_env, mu, L, unit_idx)
    return (log_w.exp() * log_joint).sum(dim=1) + 0.5 * eng.d_theta * (1.0 + _LOG_2PI) + log_sd.sum(dim=1)


def _importance(eng, nodes, param_env, mu, log_sd, L, unit_idx=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """The nodes z [B, K, d] and log(w p(y, z) / q(z)) [B, K]; exp of the latter sums to p(y)."""
    z, log_joint, eps, log_w = _at_nodes(eng, nodes, param_env, mu, L, unit_idx)
    log_q = -0.5 * (eps ** 2).sum(dim=-1) - 0.5 * eng.d_theta * _LOG_2PI - log_sd.sum(dim=1, keepdim=True)
    return z, log_w + log_joint - log_q


def _iw_bound(eng, nodes, param_env, mu, log_sd, L, unit_idx=None) -> torch.Tensor:
    """log E_q[p(y, z) / q(z)], with the mean over the nodes: the importance-weighted bound."""
    return torch.logsumexp(_importance(eng, nodes, param_env, mu, log_sd, L, unit_idx)[1], dim=1)


def unit_scores(
    eng: GLLVAMPyTorchEngine,
    mu_det: torch.Tensor,
    L_det: torch.Tensor,
    u_det: torch.Tensor,
    h_det: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the Layer 1 latents [N, d_theta] on their own scale, under q(z_i) = N(mu_i, L_i L_i')."""
    with torch.no_grad():
        l1_basis = eng._build_l1_cont_tensors(_axis_points(mu_det, L_det), eng._unpack_env(u_det, h_det)[0])
        t = torch.cat([l1_basis[sc["var"]] for sc in eng.l1_cont], dim=2)  # [N, 1 + d, d]
        sd = torch.sqrt(((t[:, 1:] - t[:, :1]) ** 2).sum(dim=1))
    return t[:, 0].cpu().numpy(), sd.cpu().numpy()


def _own_parameters(eng: GLLVAMPyTorchEngine) -> Optional[List[List[int]]]:
    """For each response k, the positions in `u` that no other response of any unit reads.

    None when these are less than half of `u`: then one graph for all responses is faster.
    """
    if len(eng.outcomes) != 1 or eng.q_u == 0:
        return None
    mask = eng.outcome_packs[eng.outcomes[0]["name"]]["mask"][:, 0]
    reads = (eng._response_reads() & mask).any(dim=1)  # [q_u, K]
    own = reads & (reads.sum(dim=1, keepdim=True) == 1)
    if 2 * int(own.sum()) < eng.q_u:
        return None
    return [torch.nonzero(own[:, k]).flatten().tolist() for k in range(own.shape[1])]


@compiled_kernels(False)
def _schur_curvature(
    eng: GLLVAMPyTorchEngine,
    loss: Callable[..., torch.Tensor],
    psi_hat: np.ndarray,
    phi_hat: np.ndarray,
    rule_1d: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    chunked: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    The exact curvature of psi = (u, h) after profiling out phi_i = (mu_i, log sd_i, L_i) (LRVB):
        H_schur = H_{psi,psi} - sum_{i=1}^N H_{psi,phi_i} H_{phi_i,phi_i}^{-1} H_{phi_i,psi}.

    `loss(psi, phi, unit_idx, prior)` is minus the objective; the first chunk of units carries the prior. With `rule_1d`
    (the nodes and weights of `elbo_1d_gh()`) the parameters that only one response of each unit reads (those of one item)
    are differentiated through the graph of that response.
    """
    t0 = time.perf_counter()
    p = len(psi_hat)
    N, r = phi_hat.shape
    n_nodes = 15 if rule_1d is None else int(rule_1d[0].numel())
    n_elem = n_nodes * eng._max_r_ov
    step = max(128, min(4_000_000 // (p * r), 1_500_000 // n_elem)) if chunked else N
    own = _own_parameters(eng) if rule_1d is not None else None
    min_eig_phi = float("inf")

    eye_p = torch.eye(p, dtype=torch.float64, device=eng.device)
    psi_t = torch.tensor(psi_hat, dtype=torch.float64, device=eng.device, requires_grad=True)
    H_psi = torch.zeros((p, p), dtype=torch.float64, device=eng.device)
    S_corr = torch.zeros((p, p), dtype=torch.float64, device=eng.device)
    whole = sorted(set(range(p)) - set(sum(own or [], [])))  # rows of H_psi from the graph of all responses
    if own is not None:
        _, lp_u, lp_h = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
        H_prior = grad_rows(torch.autograd.grad(-(lp_u + lp_h), psi_t, create_graph=True, allow_unused=True)[0], psi_t, eye_p, p)
        for rows in own:
            H_psi[rows] += H_prior[rows]

    for i0 in range(0, N, step):
        idx = None if step >= N else slice(i0, min(N, i0 + step))
        phi_c = torch.tensor(phi_hat[i0 : i0 + step], dtype=torch.float64, device=eng.device, requires_grad=True)
        n_c = len(phi_c)
        g_psi, g_phi = torch.autograd.grad(loss(psi_t, phi_c, idx, i0 == 0), (psi_t, phi_c), create_graph=True)

        H_phi = unit_hessian(g_phi, phi_c)
        ev, evec = torch.linalg.eigh(0.5 * (H_phi + H_phi.transpose(1, 2)))
        min_eig_phi = min(min_eig_phi, float(ev.min().item()))
        H_phi_inv = torch.einsum("nij,nj,nkj->nik", evec, 1.0 / torch.clamp(ev, min=1e-4), evec)

        cross = torch.zeros((p, n_c, r), dtype=torch.float64, device=eng.device)
        rows_psi, cross[whole] = grad_rows(g_psi, (psi_t, phi_c), eye_p[whole], n_c * n_elem)
        H_psi[whole] += rows_psi
        if own is not None:
            env = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])[0]
            mu, _, L = unpack_variational(phi_c, eng.d_theta, r > 2 * eng.d_theta)
            l1_tensors = eng._build_l1_cont_tensors(_axis_points(mu, L), env, unit_idx=idx)
            for j, rows in enumerate(own):
                if rows:
                    m = _eta_moments(eng, eng.outcomes[0], l1_tensors, env, slice(None) if idx is None else idx, slice(j, j + 1))
                    g_j = torch.autograd.grad(-_expected_loglik(m, *rule_1d).sum(), psi_t, create_graph=True, retain_graph=True)[0]
                    rows_psi, cross[rows] = grad_rows(g_j, (psi_t, phi_c), eye_p[rows], n_c * n_nodes)
                    H_psi[rows] += rows_psi

        cross = cross.permute(1, 0, 2)  # [n_c, p, r]
        flat = lambda x: x.permute(0, 2, 1).reshape(n_c * r, p)
        S_corr += flat(torch.bmm(cross, H_phi_inv)).T @ flat(cross)

    H_schur = (0.5 * ((H_psi - S_corr) + (H_psi - S_corr).T)).cpu().numpy()
    return H_schur, {
        "se_method": "schur",
        "se_sec": time.perf_counter() - t0,
        "schur_min_eig_phi": float(min_eig_phi),
        "schur_item_sliced": own is not None,
    }


def _compute_schur_vcov(
    eng: GLLVAMPyTorchEngine, loss: Callable[..., torch.Tensor], psi_hat: np.ndarray, phi_hat: np.ndarray, draws: int,
    rng: np.random.Generator, rule_1d: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, chunked: bool = True,
    curvature: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Normal draws of psi with the precision of `_schur_curvature()`, or with a `curvature` that is known already."""
    if len(psi_hat) == 0:
        return np.zeros((draws, 0)), {"se_method": "none"}
    H, meta = curvature or _schur_curvature(eng, loss, psi_hat, phi_hat, rule_1d, chunked)
    L_perm, perm, _, damp = rcm_cholesky(H, return_info=True)
    return sample_from_rcm_cholesky(L_perm, perm, psi_hat, draws, rng), {**meta, "damping_added": float(damp)}


def downhill(H: np.ndarray) -> Optional[np.ndarray]:
    """The direction in which a loss with gradient 0 bends down, or None at a minimum. A symmetric start can end on a saddle."""
    ev, U = np.linalg.eigh(H) if len(H) else (np.ones(1), None)
    if ev[0] > -1e-6 * abs(ev[-1]):
        return None
    v = U[:, 0]
    return v * np.sign(v[np.argmax(np.abs(v))])


@dataclass
class Layer:
    """What a layer offers to the one above it: its smallest value for given x, with the gradient and the curvature in x.

    `moved(x)`: did the layers inside change their nodes at x? `rough(x)`: a cheaper curvature, for the steps only.
    """

    value_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]]
    curvature: Optional[Callable[[np.ndarray], np.ndarray]] = None
    moved: Callable[[np.ndarray], bool] = lambda x: False
    rough: Optional[Callable[[np.ndarray], np.ndarray]] = None


def newton_step(H: np.ndarray, g: np.ndarray) -> Tuple[float, float]:
    """What a Newton step would do to a loss with gradient g and curvature H: how much it lowers the loss, and the most that it moves
    one coordinate, in sds of that coordinate."""
    ev, U = np.linalg.eigh(H)
    ev = np.maximum(ev, 1e-6)
    a = U.T @ g
    return float(np.sum(a**2 / ev) / 2.0), float(np.max(np.abs(U @ (a / ev)) / np.sqrt(U**2 @ (1.0 / ev))))


def settle(layer: Layer, x: np.ndarray, max_iter: int = 500, search: Optional[Callable[..., Any]] = None) -> Tuple[np.ndarray, Dict[str, Any], Optional[np.ndarray]]:
    """The layer x at one point: a minimum of `layer`, how it was found, and the curvature there.

    With a curvature H the steps are natural gradient steps: L-BFGS-B searches in the coordinates y of x + |H|^-1/2 y, where the
    loss is close to round, and H is renewed every few iterations. The layers inside are solved at every step.
    `search(fg, x, max_iter)` takes the place of L-BFGS-B; it returns what `minimise()` returns.
    """
    fg, curvature, moved, search = layer.value_grad, layer.curvature, layer.moved, search or minimise
    if curvature is None or len(x) == 0:
        x, fit = search(fg, x, max_iter)
        while moved(x):
            x, fit = search(fg, x, max_iter)
        return x, {**fit, "saddles_left": 0}, None
    steps = getattr(layer, "rough", None) or curvature
    H, saddles, nit, nfev, before = steps(x), 0, 0, 0, np.inf
    while True:
        ev, U = np.linalg.eigh(H)
        W = U / np.sqrt(np.maximum(np.abs(ev), 1e-6 * max(1.0, abs(ev[-1]))))
        start = x

        def rounded(y: np.ndarray) -> Tuple[float, np.ndarray]:
            value, g = fg(start + W @ y)
            return value, W.T @ g

        y, fit = search(rounded, np.zeros(len(x)), min(8, max(1, max_iter - nit)))
        x, nit, nfev = start + W @ y, nit + fit["nit"], nfev + fit["nfev"]
        fit["grad"] = np.linalg.solve(W.T, fit["grad"])
        fit.update(
            nit=nit, nfev=nfev, max_iter_used=int(max_iter), saddles_left=saddles, max_grad=float(np.max(np.abs(fit["grad"]))),
            hit_max_iter=nit >= max_iter, converged=False,
        )
        if not np.isfinite(fit["loss"]):
            return x, fit, None
        again = moved(x) and nit < max_iter
        H = steps(x)
        if again:
            continue
        left, away = newton_step(H, fit["grad"])
        # Near enough, and this round changed nothing: a direction that flattens without end, such as an sd that goes to 0
        slow = away < 0.05 and abs(left - before) < 0.1 * before
        before = left
        if steps is not curvature and (nit >= max_iter or not y.any() or left <= 1e-8 or slow):
            H = curvature(x)
        ev = np.linalg.eigvalsh(H)
        fit["min_curvature"] = float(ev[0])
        fit["newton_decrease"], fit["distance_sd"] = newton_step(H, fit["grad"])
        if fit["newton_decrease"] > 1e-8 and fit["nit"] < max_iter and y.any() and not slow:
            continue
        v = downhill(H)
        if v is None or saddles == 3:
            # A minimum: it does not bend down, no direction is flat (a parameter that runs off, or a rotation), and a Newton
            # step would move no coordinate by more than 0.05 of its sd
            fit["converged"] = bool(v is None and ev[0] > 1e-6 and fit["distance_sd"] < 0.05)
            fit["hit_max_iter"] = bool(fit["hit_max_iter"] and not fit["converged"])
            return x, fit, H
        x, saddles = x + 0.5 * v, saddles + 1


def pack_fit_result(
    eng: GLLVAMPyTorchEngine,
    psi_hat: np.ndarray,
    log_evidence: float,
    converged: bool,
    draws_u: Optional[np.ndarray] = None,
    draws_h: Optional[np.ndarray] = None,
    draws: int = 200,
    unit_mean: Optional[np.ndarray] = None,
    unit_sd: Optional[np.ndarray] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> FitResult:
    """
    One-line FitResult builder for solvers: estimates, sds and covariances are those of the draws on the natural scale.
    For point-only estimators (e.g. GVEM / IW-GVEM without SE), leave `draws_u=None, draws_h=None`.
    """
    from .engine import FitResult  # engine.py imports this file

    point = draws_u is None or draws_h is None
    if point:
        psi = np.repeat(np.asarray(psi_hat, dtype=np.float64)[None, :], max(2, int(draws)), axis=0)
        draws_u, draws_h = psi[:, : eng.q_u], psi[:, eng.q_u :]
    x = eng._to_natural_batch(draws_u, draws_h)
    p = x.shape[1]
    vcov = np.full((p, p), np.nan if point else 0.0) if point or p == 0 else np.atleast_2d(np.cov(x, rowvar=False))
    return FitResult(
        par_names=eng.par_names,
        estimate=x[0].copy() if point else x.mean(axis=0),
        sd=np.sqrt(np.maximum(np.diag(vcov), 0.0)),
        vcov=vcov,
        draws=x,
        log_evidence=float(log_evidence),
        converged=bool(converged),
        unit_mean=unit_mean,
        unit_sd=unit_sd,
        diagnostics=dict(diagnostics or {}),
    )


def adaptive_max_iter(eng: GLLVAMPyTorchEngine, full_cov: Optional[bool] = None) -> int:
    """Recommended L-BFGS-B max_iter scaling smoothly with joint (psi, phi) problem size."""
    full = (1 < eng.d_theta <= 8) if full_cov is None else bool(full_cov)
    n_vars = eng.q_u + eng.dim_h + eng.n_units * phi_dim(eng.d_theta, full)
    return int(max(400, min(2000, round(250.0 + 40.0 * math.sqrt(max(1, n_vars) / 100.0)))))


def _unit_chunks(eng: GLLVAMPyTorchEngine, n_nodes: int) -> List[Optional[slice]]:
    """[None] (all units at once), or slices of the units that keep units x nodes x responses, and so the memory, bounded."""
    step = max(128, 1_500_000 // (n_nodes * eng._max_r_ov))
    return [None] if step >= eng.n_units else [slice(i, min(eng.n_units, i + step)) for i in range(0, eng.n_units, step)]


_NOT_FINITE = 1e30  # with a zero gradient: the line search steps back


def minimise(
    fg: Callable[[np.ndarray], Tuple[float, np.ndarray]], x: np.ndarray, max_iter: int, ftol: float = 1e-11, gtol: float = 1e-5, maxcor: int = 20,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """L-BFGS-B on a function that returns (value, gradient). Where it cannot be computed the line search steps back."""

    def safe(x: np.ndarray) -> Tuple[float, np.ndarray]:
        try:
            value, g = fg(x)
        except torch.linalg.LinAlgError:
            return _NOT_FINITE, np.zeros_like(x)
        return (value, g) if np.isfinite(value) and np.isfinite(g).all() else (_NOT_FINITE, np.zeros_like(g))

    res = optimize.minimize(
        safe, x, method="L-BFGS-B", jac=True, options={"maxiter": int(max_iter), "ftol": ftol, "gtol": gtol, "maxcor": int(maxcor)},
    )
    max_grad = float(np.max(np.abs(res.jac), initial=0.0))
    ok = bool(res.fun < _NOT_FINITE and (res.success or max_grad < 1e-2))
    return res.x, {
        "loss": float(res.fun) if res.fun < _NOT_FINITE else float("nan"), "converged": ok, "nit": int(res.nit), "nfev": int(res.nfev),
        "max_iter_used": int(max_iter), "hit_max_iter": bool(not ok and res.nit >= max_iter), "max_grad": max_grad, "grad": np.asarray(res.jac, dtype=np.float64),
    }


def _distance(factors: Sequence[Any], gradients: Sequence[np.ndarray]) -> float:
    """How far psi is from the optimum: the length of the Newton step in posterior sds, for one parameter on average."""
    steps = sum(float(g @ solve_from_rcm_cholesky(L, perm, g)) for (L, perm), g in zip(factors, gradients) if len(g))
    return math.sqrt(max(steps, 0.0) / max(1, sum(len(g) for g in gradients)))


class _Variational:
    """
    The unknowns of a variational fit, and all that does not depend on the bound.

    psi = (u, h) belongs to all units. Row i of phi holds (mu_i, log sd_i, L_i) of q(z_i) = N(mu_i, L_i L_i').
    A loss is a function `loss(psi, phi, unit_idx, prior)`; `_loss()` makes one from the bound of a unit.
    """

    def __init__(self, eng: GLLVAMPyTorchEngine, method: str = "iwvi", cov: str = "auto", seed: int = 1) -> None:
        require_joint_mode(method, eng.unknown_scale_vars)
        if eng.d_theta <= 0:
            raise ValueError(f"{method}() needs continuous latent variables; use theta = 'exact'.")
        if eng.C_classes > 1:
            raise ValueError(f"{method}() does not support discrete Layer 1 latents (C_classes = {eng.C_classes}); use theta = 'exact'.")
        self.t0 = time.perf_counter()
        self.eng = eng
        self.method = method
        self.device = eng.device
        self.n_units, self.d_theta, self.q_u, self.dim_h = eng.n_units, eng.d_theta, eng.q_u, eng.dim_h
        self.p_psi = eng.q_u + eng.dim_h
        self.full_cov = (cov == "full") or (cov == "auto" and 1 < eng.d_theta <= 8)
        self.r_phi = phi_dim(eng.d_theta, self.full_cov)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.torch_gen = torch.Generator(device=eng.device).manual_seed(self.seed)

    def _tensor(self, x: Any) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.float64, device=self.device)

    def _start(self, log_sd: float = -0.35) -> Tuple[np.ndarray, np.ndarray]:
        phi = np.zeros((self.n_units, self.r_phi))
        phi[:, self.d_theta : 2 * self.d_theta] = log_sd
        return np.concatenate(self.eng._smart_init()), phi

    def _loss(
        self, bound: Callable[..., torch.Tensor], psi: torch.Tensor, phi: torch.Tensor,
        unit_idx: Any = None, prior: bool = True, scale: float = 1.0,
    ) -> torch.Tensor:
        """-(sum of the bounds of the units with data + log prior), for the units `unit_idx` whose rows are in `phi`."""
        env, lp_u, lp_h = self.eng._unpack_env(psi[: self.q_u], psi[self.q_u :])
        value = bound(env, *unpack_variational(phi, self.d_theta, self.full_cov), unit_idx)
        has_obs = self.eng.has_obs_unit if unit_idx is None else self.eng.has_obs_unit[unit_idx]
        total = torch.where(has_obs, value, torch.zeros_like(value)).sum() * scale
        return -(total + lp_u + lp_h) if prior else -total

    def _value_and_grad(
        self, loss: Callable[..., torch.Tensor], psi: np.ndarray, phi: np.ndarray,
        chunks: Sequence[Optional[slice]] = (None,), free_phi: bool = True,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Value and gradients of a loss, chunk by chunk; the first chunk carries the prior. phi has no gradient unless free."""
        psi_t, phi_t = self._tensor(psi).requires_grad_(), self._tensor(phi)
        value, g_psi, g_phi = 0.0, torch.zeros_like(psi_t), []
        for c, idx in enumerate(chunks):
            phi_c = (phi_t if idx is None else phi_t[idx]).requires_grad_(free_phi)
            out = loss(psi_t, phi_c, idx, c == 0)
            grads = torch.autograd.grad(out, (psi_t, phi_c) if free_phi else (psi_t,), materialize_grads=True)
            value += float(out.item())
            g_psi = g_psi + grads[0]
            g_phi += grads[1:]
        return value, g_psi.cpu().numpy(), torch.cat(g_phi).cpu().numpy() if free_phi else np.zeros(0)

    def _lbfgs(
        self, loss: Callable[..., torch.Tensor], psi: np.ndarray, phi: np.ndarray, max_iter: Optional[int] = None,
        chunks: Sequence[Optional[slice]] = (None,), free_phi: bool = True,
        ftol: float = 1e-11, gtol: float = 1e-5, maxcor: int = 20,
    ) -> Dict[str, Any]:
        """Minimise a loss over (psi, phi), or over psi alone, by SciPy's L-BFGS-B."""
        n_max = adaptive_max_iter(self.eng, self.full_cov) if max_iter is None or int(max_iter) <= 0 else int(max_iter)

        def split(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return x[: self.p_psi], x[self.p_psi :].reshape(phi.shape) if free_phi else phi

        def fg(x: np.ndarray) -> Tuple[float, np.ndarray]:
            value, g_psi, g_phi = self._value_and_grad(loss, *split(x), chunks, free_phi)
            return value, np.concatenate([g_psi, g_phi.reshape(-1)])

        x, info = minimise(fg, np.concatenate([psi, phi.reshape(-1)]) if free_phi else psi, n_max, float(ftol), float(gtol), maxcor)
        psi_hat, phi_hat = split(x)
        return {"psi": psi_hat, "phi": phi_hat, **info}

    def _adam(
        self, bound: Callable[..., torch.Tensor], psi: np.ndarray, phi_of: Callable[[Any], torch.Tensor],
        params: Sequence[torch.Tensor], max_iter: int, batch_size: int, lr: float, lr_end: float, weight_decay: float = 0.0,
    ) -> Tuple[np.ndarray, List[float]]:
        """Maximise a bound over psi and the `params` behind `phi_of(units)` (a table, or a network) on random batches of units.

        Returns psi and the bound at every step.
        """
        psi_t = self._tensor(psi).requires_grad_()
        opt = torch.optim.AdamW([{"params": params, "weight_decay": weight_decay}, {"params": [psi_t], "weight_decay": 0.0}], lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_iter), eta_min=float(lr) * lr_end)
        seen = torch.nonzero(self.eng.has_obs_unit).squeeze(-1)
        n, size = len(seen), batch_size
        idx, scale, trace = None if n == self.n_units else seen, 1.0, []
        for _ in range(max_iter):
            if 0 < size < n:
                idx, scale = seen[torch.randperm(n, generator=self.torch_gen, device=self.device)[:size]], n / size
            opt.zero_grad()
            loss = self._loss(bound, psi_t, phi_of(idx).to(torch.float64), idx, scale=scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*params, psi_t], max_norm=20.0)
            opt.step()
            sched.step()
            trace.append(-float(loss.item()))
        return psi_t.detach().cpu().numpy(), trace

    def _hessian_draws(
        self, loss: Callable[..., torch.Tensor], psi: np.ndarray, phi: np.ndarray,
        chunks: Sequence[Optional[slice]], coloring: Any, draws: int,
    ) -> Tuple[np.ndarray, float]:
        """Normal draws of psi from the curvature at fixed phi, by differences of the gradient, u and h apart; the damping added."""
        H, g = self._hessian(loss, psi, phi, chunks, coloring)
        L, perm, _, damping = rcm_cholesky(H, return_info=True)
        self.distance = _distance([(L, perm)], [g])
        return sample_from_rcm_cholesky(L, perm, psi, draws, self.rng), damping

    @compiled_kernels(False)  # torch.compile has no second derivatives
    def _hessian(
        self, loss: Callable[..., torch.Tensor], psi: np.ndarray, phi: np.ndarray, chunks: Sequence[Optional[slice]], coloring: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The Hessian and the gradient of a loss in psi = (u, h), phi held, by automatic differentiation.

        Parameters of one group of the `coloring` of u do not meet, so one backward pass gives the rows of all of them. Without a
        coloring only the rows of h are computed, and the block of u is left 0.
        """
        q, m = self.q_u, self.dim_h
        groups = np.zeros((0, q)) if coloring is None else group_seeds(q, coloring[2])
        seeds = np.vstack([np.hstack([groups, np.zeros((len(groups), m))]), np.hstack([np.zeros((m, q)), np.eye(m)])])
        psi_t, phi_t, seeds = self._tensor(psi).requires_grad_(), self._tensor(phi), self._tensor(seeds)
        rows, g = torch.zeros_like(seeds), torch.zeros_like(psi_t)
        for c, idx in enumerate(chunks):
            out = torch.autograd.grad(loss(psi_t, phi_t if idx is None else phi_t[idx], idx, c == 0), psi_t, create_graph=True)[0]
            size = (self.n_units if idx is None else len(range(*idx.indices(self.n_units)))) * self.eng._max_r_ov * 64
            rows, g = rows + grad_rows(out, psi_t, seeds, size), g + out.detach()
        rows, H = rows.cpu().numpy(), np.zeros((q + m, q + m))
        if len(groups):
            H[:q, :q] = from_groups(coloring, rows[: len(groups), :q].T).toarray()
        H[q:] = rows[len(groups) :]
        H[:, q:] = H[q:].T
        return 0.5 * (H + H.T), g.cpu().numpy()

    def _finish(
        self, psi: np.ndarray, phi: np.ndarray, log_evidence: float, converged: bool, draws: int, diagnostics: Dict[str, Any],
        se: str = "none", loss: Any = None, chunks: Sequence[Optional[slice]] = (None,), coloring: Any = None,
        units: Optional[Tuple[np.ndarray, np.ndarray]] = None, **schur: Any,
    ) -> FitResult:
        """The optimum -> draws of psi, person scores (`units`, or those of q) and a FitResult.

        `se` is "schur" (phi moves with psi), "none", or a name for the curvature at fixed phi, which needs a `coloring`.
        """
        x, meta = None, {"se_method": "none"}  # the draws of psi
        if se == "schur":
            H = schur.pop("curvature", None) or _schur_curvature(self.eng, loss, psi, phi, **schur) if self.p_psi > 0 else None
            x, meta = _compute_schur_vcov(self.eng, loss, psi, phi, draws, self.rng, curvature=H)
            if H is not None and loss is not None:
                g = self._value_and_grad(loss, psi, phi, chunks, free_phi=False)[1]
                meta["distance_sd"] = newton_step(H[0], g)[1]
        elif self.p_psi > 0 and se != "none":
            x, damping = self._hessian_draws(loss, psi, phi, chunks, coloring, draws)
            meta = {"se_method": se, "distance_sd": self.distance, "damping_added": damping, "n_colors": len(coloring[2]), "n_colors_cond": len(coloring[2])}
        if units is None:
            mu, _, L = unpack_variational(self._tensor(phi), self.d_theta, self.full_cov)
            units = unit_scores(self.eng, mu, L, *self._tensor(psi).split([self.q_u, self.dim_h]))
        return pack_fit_result(
            self.eng, psi, log_evidence, converged and meta.get("damping_added", 0.0) <= 1e-3  # a mode has positive curvature
            and meta.get("distance_sd", 0.0) <= 0.25,  # and Adam can stop before it
            draws_u=None if x is None else x[:, : self.q_u], draws_h=None if x is None else x[:, self.q_u :],
            draws=draws, unit_mean=units[0], unit_sd=units[1],
            diagnostics={
                "method": self.method,
                "outer_method": diagnostics.get("method", self.method),
                "device": str(self.device),
                "seed": self.seed,
                "compile_sec": self.eng.compile_sec,
                "fit_sec": time.perf_counter() - self.t0,
                "q_u": self.q_u,
                "dim_h": self.dim_h,
                "cov_type": "full" if self.full_cov else "diag",
                "pareto_k_h": None,
                **meta,
                **diagnostics,
            },
        )


def _posterior_moments(
    prob: _Variational, nodes: Callable[..., Any], psi: np.ndarray, phi: np.ndarray, chunks: Sequence[Optional[slice]],
    values: Callable[..., torch.Tensor],
) -> List[torch.Tensor]:
    """Mean and covariance of `values(z, param_env, unit_idx)` [B, K, m] for each unit, with the importance weights."""
    eng, out = prob.eng, []
    with torch.no_grad():
        psi_t, phi_t = prob._tensor(psi), prob._tensor(phi)
        env = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])[0]
        for idx in chunks:
            q = unpack_variational(phi_t if idx is None else phi_t[idx], eng.d_theta, prob.full_cov)
            z, log_ratio = _importance(eng, nodes, env, *q, idx)
            w, x = torch.softmax(log_ratio, dim=1), values(z, env, idx)
            mean = torch.einsum("nq,nqk->nk", w, x)
            dx = x - mean.unsqueeze(1)
            out.append((mean, torch.einsum("nq,nqi,nqj->nij", w, dx, dx)))
    return [torch.cat(x) for x in zip(*out)]


def _weighted_scores(prob: _Variational, nodes: Any, psi: np.ndarray, phi: np.ndarray, chunks: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the latents of each unit on their own scale, with the importance weights."""

    def latents(z: torch.Tensor, env: Dict[str, torch.Tensor], idx: Any) -> torch.Tensor:
        t = prob.eng._build_l1_cont_tensors(z, env, unit_idx=idx)
        return torch.cat([t[sc["var"]] for sc in prob.eng.l1_cont], dim=-1)

    mean, cov = _posterior_moments(prob, nodes, psi, phi, chunks, latents)
    return mean.cpu().numpy(), torch.sqrt(cov.diagonal(dim1=1, dim2=2).clamp(min=0.0)).cpu().numpy()


def _shifted_sobol(n_units: int, K: int, d: int, seed: int, device: torch.device) -> torch.Tensor:
    """[N, K, d] normal nodes: one mirrored Sobol set, shifted at random for each unit so that their errors cancel."""
    gen = torch.Generator().manual_seed(int(seed))
    u = torch.quasirandom.SobolEngine(d, scramble=True, seed=int(seed)).draw(max(1, K // 2), dtype=torch.float64)
    u = (u + torch.rand((n_units, 1, d), generator=gen, dtype=torch.float64)) % 1.0
    e = torch.special.ndtri(u.clamp(1e-6, 1.0 - 1e-6))
    return torch.cat([e, -e], dim=1).to(device)


def _solve_iwvi_layers(eng: GLLVAMPyTorchEngine, K: int, max_iter: Optional[int], draws: int, seed: int, cov: str) -> FitResult:
    """
    The importance-weighted bound, solved one layer at a time, for predictors that are linear in the latents:
      1. The solution of K = 1: natural gradient steps give q of each unit, and it is held from here on.
      2. psi alone maximises the bound on K quasi-random nodes of q. The weights repair what the normal q misses.
    The reported bound is on new nodes, because psi fits the error of its own.
    """
    prob, _, how = _setup_1d(eng, "full" if cov == "auto" and eng.d_theta > 1 else cov, seed, "auto")
    units, n_max = LinearUnits(prob, how), max_iter or 500
    psi, first, _ = settle(units, prob._start()[0], n_max)
    phi = units(psi)
    K = 2 * max(1, (K + 1) // 2)

    def on_nodes(K: int, seed: int) -> Tuple[Any, List[Optional[slice]], Any]:
        eps = _shifted_sobol(eng.n_units, K, eng.d_theta, seed, eng.device)
        nodes = lambda idx, B: (eps if idx is None else eps[idx], eps.new_full((K,), -math.log(K)))
        return nodes, _unit_chunks(eng, K), partial(prob._loss, partial(_iw_bound, eng, nodes))

    nodes, chunks, loss = on_nodes(K, seed)
    held = []
    for i in chunks:  # z and log(w / q(z)) of every node, for the curvature
        mu, log_sd, L = unpack_variational(prob._tensor(phi if i is None else phi[i]), eng.d_theta, prob.full_cov)
        eps, log_w = nodes(i, len(mu))
        log_q = -0.5 * (eps ** 2).sum(dim=2) - 0.5 * eng.d_theta * _LOG_2PI - log_sd.sum(dim=1, keepdim=True)
        held.append((mu.unsqueeze(1) + torch.einsum("nij,nkj->nki", L, eps), log_w - log_q, i))
    psi, fit, H = settle(
        Layer(lambda x: prob._value_and_grad(loss, x, phi, chunks, free_phi=False)[:2], Units(eng, held).curvature), psi, n_max,
    )
    with torch.no_grad():
        env = eng._unpack_env(*prob._tensor(psi).split([prob.q_u, eng.dim_h]))[0]
        w = torch.cat([torch.softmax(eng._unit_log_joint_cont(z, env, unit_idx=i) + log_w, dim=1) for z, log_w, i in held])
    ess = 1.0 / (w ** 2).sum(dim=1)[eng.has_obs_unit]
    _, new_chunks, new_loss = on_nodes(max(256, 2 * K), seed + 1)
    return prob._finish(
        psi, phi, -prob._value_and_grad(new_loss, psi, phi, new_chunks, free_phi=False)[0], fit["converged"] and units.solved, draws,
        {
            "rule": "mc", "objective": "iwvi", "optimizer": "natural gradient", "K": K, "ess_min": float(ess.min()),
            "ess_median": float(ess.median()), "first_nit": first["nit"],
            **{k: fit[k] for k in ("nit", "max_iter_used", "hit_max_iter", "max_grad", "saddles_left", "min_curvature", "newton_decrease", "distance_sd") if k in fit},
        },
        se="schur" if H is not None else "none", curvature=(H, {"se_method": "louis"}), units=_weighted_scores(prob, nodes, psi, phi, chunks),
    )


def _solve_iwvi_mc(
    eng: GLLVAMPyTorchEngine, K: int, batch_size: int, max_iter: int, lr: float, draws: int, seed: int, cov: str, se: str,
    pretrain_dtype: str,
) -> FitResult:
    """Adam with fresh Monte Carlo nodes in every step; K = 1 is the ELBO, K > 1 the importance-weighted bound."""
    prob = _Variational(eng, "iwvi", cov, seed)
    dtype = _resolve_pretrain_dtype(pretrain_dtype, eng.device)
    iw = K > 1
    unit_bound = _iw_bound if iw else _node_elbo

    def draw(n_units: int, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = torch.randn((n_units, n, eng.d_theta), generator=prob.torch_gen, dtype=torch.float64, device=eng.device)
        return eps, eps.new_full((n,), -math.log(n))

    psi, phi = prob._start(log_sd=-0.3)
    table = torch.tensor(phi, dtype=dtype, device=eng.device, requires_grad=True)
    psi, trace = prob._adam(
        partial(unit_bound, eng, lambda idx, B: draw(B, K)), psi, lambda idx: table if idx is None else table[idx], [table],
        max_iter, batch_size, lr, lr_end=0.1,
    )
    phi = table.detach().to(torch.float64).cpu().numpy()

    # "auto": the Schur complement needs a stationary phi. On fixed nodes the ELBO has one. The importance-weighted bound has
    # none (q_i would collapse onto one node), so there phi is held and the nodes are many quasi-random ones.
    use_schur = se == "schur" or (
        se == "auto" and not iw and eng.d_theta <= 6 and eng.n_units * prob.r_phi <= 25000 and prob.p_psi <= 300
    )
    diagnostics: Dict[str, Any] = {}
    if iw and se in ("auto", "qmc"):
        se, n_eval, coloring = "qmc_marginal_hess", max(64, 4 * K), eng.coloring
        eps = _shifted_sobol(eng.n_units, n_eval, eng.d_theta, prob.seed, eng.device)
        nodes = lambda idx, B: (eps if idx is None else eps[idx], eps.new_full((n_eval,), -math.log(n_eval)))
        diagnostics["K_qmc"] = n_eval
    else:
        n_eval = max(16 if iw else 32, K)
        eps, log_w = draw(eng.n_units, n_eval)
        nodes = lambda idx, B: (eps if idx is None else eps[idx], log_w)
        # At fixed nodes the ELBO is a sum over responses, so items do not meet; the weights of the other bound tie them
        coloring = None if use_schur else _conditional_coloring(eng) if not iw else eng.coloring
        se = "schur" if use_schur else "cond_hess"
    chunks = _unit_chunks(eng, n_eval)
    loss = partial(prob._loss, partial(unit_bound, eng, nodes))

    # psi stays where Adam left it: a search on these fixed nodes would fit their error. So the bound on them is honest.
    log_evidence = -prob._value_and_grad(loss, psi, phi, chunks)[0]

    # Converged: the mean of the last steps is within 5 % of the mean of the steps before them
    w = min(40, len(trace) // 4)
    last, before = (np.mean(trace[-w:]), np.mean(trace[-2 * w : -w])) if w >= 5 else (0.0, 0.0)
    return prob._finish(
        psi, phi, log_evidence, bool(np.isfinite(log_evidence) and abs(last - before) / max(abs(last), 1.0) < 0.05), draws,
        {
            "rule": "mc", "objective": "iwvi" if iw else "elbo", "optimizer": "adam", "K": K, "max_iter": max_iter,
            "pretrain_dtype": str(dtype).replace("torch.", ""), **diagnostics,
        },
        se=se, loss=loss, chunks=chunks, coloring=coloring,
    )


def _solve_iwvi_gh(
    eng: GLLVAMPyTorchEngine, max_iter: Optional[int], draws: int, seed: int, cov: str,
) -> FitResult:
    """
    Importance-weighted Gauss-Hermite VI (d_theta <= 3), in two stages so that q cannot exploit the error of the quadrature:
      1. (psi, phi) maximise the ELBO on the product grid. The expectation is outside the log, so it stays a lower bound.
      2. psi alone maximises the importance-weighted marginal likelihood on the nodes of the held q. Up to two times,
         q moves to the posterior mean and covariance and the search starts again.
    """
    prob = _Variational(eng, "iwvi", cov, seed)
    d = eng.d_theta
    if d > 3:
        raise ValueError(f"K > 1 with rule = 'gh' needs d_theta <= 3 (got {d}); use rule = 'mc', or K = 1.")
    Z, log_w = (prob._tensor(x) for x in gh_grid_nd(d, eng.n_points))
    log_w = log_w - torch.logsumexp(log_w, dim=0)
    nodes = lambda idx, B: (Z, log_w)
    chunks = _unit_chunks(eng, len(log_w))
    elbo, marginal = (partial(prob._loss, partial(f, eng, nodes)) for f in (_node_elbo, _iw_bound))

    posterior_moments = lambda values: _posterior_moments(prob, nodes, psi, phi, chunks, values)
    psi, phi = prob._start()
    max_iter = 400 if max_iter is None else max_iter
    fit = prob._lbfgs(elbo, psi, phi, max_iter, chunks, ftol=1e-10, gtol=1e-4)
    psi, phi, stage1_nit, stage2_nit, n_reanchor = fit["psi"], fit["phi"], fit["nit"], 0, 0
    while prob.p_psi > 0:
        before = psi
        fit = prob._lbfgs(marginal, psi, phi, min(200, max_iter), chunks, free_phi=False)
        psi, stage2_nit = fit["psi"], stage2_nit + fit["nit"]
        if n_reanchor == 2 or np.max(np.abs(psi - before)) <= 1e-3:
            break
        n_reanchor += 1
        mean, cov_z = posterior_moments(lambda z, env, idx: z)
        if prob.full_cov:
            L = torch.linalg.cholesky(cov_z + 1e-4 * torch.eye(d, dtype=torch.float64, device=eng.device))
        else:
            L = torch.diag_embed(torch.sqrt(cov_z.diagonal(dim1=1, dim2=2).clamp(min=2.5e-3, max=9.0)))
        i, j = torch.tril_indices(d, d, offset=-1)
        new = torch.cat([mean, L.diagonal(dim1=1, dim2=2).log(), L[:, i, j]], dim=1)[:, : prob.r_phi]
        phi = np.where(eng.has_obs_unit.cpu().numpy()[:, None], new.cpu().numpy(), phi)

    log_evidence = -fit["loss"] if prob.p_psi > 0 else -prob._value_and_grad(marginal, psi, phi, chunks)[0]

    return prob._finish(
        psi, phi, log_evidence, fit["converged"] and np.isfinite(log_evidence), draws,
        {
            "rule": "gh", "objective": "iwvi_gh", "optimizer": "lbfgs", "n_points": eng.n_points,
            "nit": stage2_nit, "stage1_nit": stage1_nit, "n_reanchor": n_reanchor,
        },
        se="marginal_gh_hess", loss=marginal, chunks=chunks, coloring=eng.coloring,
        units=_weighted_scores(prob, nodes, psi, phi, chunks),
    )


def solve_iwvi(
    eng: GLLVAMPyTorchEngine,
    K: Optional[int] = None,
    rule: Optional[str] = None,
    amortized: bool = False,
    max_iter: Optional[int] = None,
    draws: int = 1000,
    seed: int = 1,
    cov: str = "auto",
    se: str = "auto",
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    polish: Optional[int] = None,
    hidden: Optional[int] = None,
    pretrain_dtype: Optional[str] = None,
) -> FitResult:
    """
    Variational inference with a normal distribution q for the latents of each unit, and K importance samples.

    `rule="mc"` (default) with a predictor that is linear in the latents: q from natural gradient steps, then psi on K = 64
    quasi-random nodes. For another predictor, or when `batch_size` or `lr` is given, Adam with K = 16 new nodes in every step.
    `rule="gh"` uses quadrature, for K = 1 and any d_theta, or K > 1 and d_theta <= 3.
    `amortized=True`: a network returns q; this is the bound of `rule="gh"` with K = 1.
    None takes the default. An argument that the chosen way does not use is an error.
    """
    adam = {"batch_size": batch_size, "lr": lr, "pretrain_dtype": pretrain_dtype}
    if rule is None:  # one sample is no importance weighting: a linear predictor then needs one-dimensional integrals only
        one = K is not None and int(K) == 1 and all(v is None for v in adam.values()) and _is_eta_affine_in_theta(eng)
        rule = "gh" if amortized or one else "mc"
    rule = str(rule).lower()
    in_layers = rule == "mc" and all(v is None for v in adam.values()) and se != "cond" and _is_eta_affine_in_theta(eng)
    K = (1 if amortized else 64 if in_layers else 16) if K is None else int(K)
    se = str(se).lower()
    way = f"theta = 'normal' (rule = '{rule}', K = {K}{', amortized' if amortized else ''})"
    if rule not in ("mc", "gh") or K < 1:
        raise ValueError("`rule` is 'mc' or 'gh', and K is at least 1.")
    if amortized and (rule != "gh" or K != 1):
        raise ValueError("amortized = True has one way: rule = 'gh' with K = 1.")
    if rule == "gh" and eng.n_points < 5:
        raise ValueError(f"{way} needs n_points of at least 5 (got {eng.n_points}).")
    network = {"polish": polish, "hidden": hidden}
    unused = [k for k, v in {**({} if amortized or rule == "mc" else adam), **({} if amortized else network)}.items() if v is not None]
    if unused:
        raise ValueError(f"{way} does not use `{unused[0]}`.")
    known = ("auto", "qmc", "cond") if rule == "mc" and K > 1 else ("auto",) if K > 1 else ("auto", "schur", "cond")
    if se not in known:
        raise ValueError(f"{way} has no standard errors of type se = '{se}'; use one of {', '.join(known)}.")

    draws = max(2, int(draws))
    max_iter = None if max_iter is None else max(1, int(max_iter))
    if rule == "gh" and not amortized:
        return _solve_iwvi_gh(eng, max_iter, draws, seed, cov) if K > 1 else solve_gvaq(eng, max_iter, draws, seed, cov, se)
    if in_layers and K > 1:
        return _solve_iwvi_layers(eng, K, max_iter, draws, seed, cov)
    how = dict(
        max_iter=800 if max_iter is None else max_iter, batch_size=500 if batch_size is None else int(batch_size),
        lr=0.04 if lr is None else float(lr),
        pretrain_dtype=pretrain_dtype or "auto", draws=draws, seed=seed, cov=cov, se=se,
    )
    if amortized:
        return solve_amvi(eng, hidden=64 if hidden is None else int(hidden), polish=40 if polish is None else int(polish), **how)
    return _solve_iwvi_mc(eng, K, **how)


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


def _setup_1d(eng: GLLVAMPyTorchEngine, cov: str, seed: int, se: str) -> Tuple[_Variational, Any, Dict[str, Any]]:
    """The loss with `elbo_1d_gh()`, its chunks, and how to get the standard errors."""
    prob = _Variational(eng, "iwvi", cov, seed)
    if not _is_eta_affine_in_theta(eng):
        raise ValueError(
            'K = 1 with rule = "gh", or amortized, needs a predictor that is linear in the latent variables. '
            'Use theta = "exact", or K = 16.'
        )
    rule = gh_1d(eng.n_points, eng.device)

    def bound(param_env, mu, log_sd, L, unit_idx=None):
        return elbo_1d_gh(eng, mu, log_sd, L, param_env, *rule, unit_idx=unit_idx)

    how = {"loss": partial(prob._loss, bound), "chunks": _unit_chunks(eng, len(rule[0])), "se": "schur"}
    if se in ("auto", "schur"):
        how["rule_1d"] = rule
    else:
        how.update(se="naive_hess", coloring=_conditional_coloring(eng))
    return prob, bound, how


def _pack(m: torch.Tensor, L: torch.Tensor, r_phi: int) -> torch.Tensor:
    """phi [B, r_phi] of N(m, L L')."""
    i, j = torch.tril_indices(m.shape[1], m.shape[1], offset=-1)
    return torch.cat([m, L.diagonal(dim1=1, dim2=2).log(), L[:, i, j]], dim=1)[:, :r_phi]


def _spread(P: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The inverse of each precision, and which were not positive: far from the solution a loss can bend the wrong way."""
    R, bad = torch.linalg.cholesky_ex(P)
    if bool(bad.any()):
        ev, U = torch.linalg.eigh(P[bad > 0])
        R[bad > 0] = torch.linalg.cholesky(torch.einsum("bij,bj,bkj->bik", U, ev.abs().clamp(min=0.1), U))
    return torch.cholesky_inverse(R), bad


def _relax(
    rate: torch.Tensor, last: Optional[torch.Tensor], step: torch.Tensor, spread: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The length [B, 1] of the next step of each unit, from its last two (Aitken): shorter where the steps go back and forth."""
    now = torch.cat([step, spread.flatten(1)], dim=1)
    if last is None:
        return rate, now
    change = now - last
    size = (change ** 2).sum(dim=1, keepdim=True)
    new = -rate * (last * change).sum(dim=1, keepdim=True) / torch.where(size > 0.0, size, 1.0)
    return torch.where(size > 0.0, new, rate).clamp(0.05, 1.0), now


class NormalUnits:
    """
    The layer of theta with a normal distribution for each unit: for given psi, the N(m, S) that minimises `loss`.

    The Bayesian learning rule (Khan & Rue, 2023) for any loss that is a sum over the units of a function of (m, S), its entropy
    included, with full steps:

        S^-1 <- S^-1 + 2 dloss / dS         m <- m - S dloss / dm

    Both derivatives come from automatic differentiation, so nothing is asked of the loss; it must have a minimum in (m, S).
    `loss(psi, phi, unit_idx, prior)` is the one of `_Variational._loss()`, `chunks` the units to evaluate together.
    """

    def __init__(self, prob: _Variational, loss: Callable[..., torch.Tensor], chunks: Sequence[Optional[slice]] = (None,), curvature: bool = True):
        self.prob, self.loss, self.chunks = prob, loss, chunks
        d, N = prob.d_theta, prob.n_units
        self.m = torch.zeros((N, d), device=prob.device)
        self.S = torch.eye(d, device=prob.device).expand(N, d, d).clone()
        self.solved, self.steps, self.rule = False, 0, None
        self.meta: Dict[str, Any] = {}
        if not curvature:
            self.curvature = None

    def _solve(self, psi: torch.Tensor, idx: Any, tol: float = 1e-8, max_iter: int = 200) -> bool:
        part = slice(None) if idx is None else idx
        m, S = self.m[part], self.S[part]
        rate, last = torch.ones((len(m), 1), device=m.device), None
        for _ in range(max_iter):
            with torch.enable_grad():
                m_t, S_t = m.detach().requires_grad_(), S.detach().requires_grad_()
                g, G = torch.autograd.grad(self.loss(psi, _pack(m_t, torch.linalg.cholesky(S_t), self.prob.r_phi), idx, False), (m_t, S_t))
            P = torch.linalg.inv(S) + (G + G.transpose(1, 2))
            new, bad = _spread(P if self.prob.full_cov else torch.diag_embed(torch.diagonal(P, dim1=1, dim2=2)))
            step = -torch.einsum("bij,bj->bi", new, g)
            size = torch.maximum(step.abs().amax(dim=1), (new - S).abs().amax(dim=(1, 2))).unsqueeze(1)
            rate, last = _relax(rate, last, step, new - S)
            m, S = m + rate * step, S + rate.unsqueeze(2) * (new - S)
            self.steps += 1
            if float(size.max()) < tol and not bool(bad.any()):
                break
        self.m[part], self.S[part] = m, S
        return bool(float(size.max()) < 1e-5 and not bad.any())

    def __call__(self, psi: np.ndarray) -> np.ndarray:
        """phi at the solution for psi. It starts from the last solution."""
        prob = self.prob
        psi_t = prob._tensor(psi)
        if not (torch.isfinite(self.m).all() and torch.isfinite(self.S).all()):
            self.m, self.S = torch.zeros_like(self.m), torch.eye(prob.d_theta, device=prob.device).expand_as(self.S).clone()
        self.solved = all([self._solve(psi_t, idx) for idx in self.chunks])
        return self.phi()

    def value_grad(self, psi: np.ndarray) -> Tuple[float, np.ndarray]:
        return self.prob._value_and_grad(self.loss, psi, self(psi), self.chunks, free_phi=False)[:2]

    def curvature(self, psi: np.ndarray) -> np.ndarray:
        """In psi, with the distributions of the units moving along."""
        H, self.meta = _schur_curvature(self.prob.eng, self.loss, psi, self(psi), self.rule, chunked=self.rule is not None)
        return H

    def moved(self, psi: np.ndarray) -> bool:
        return False

    def phi(self) -> np.ndarray:
        return _pack(self.m, torch.linalg.cholesky(self.S), self.prob.r_phi).cpu().numpy()


class LinearUnits(NormalUnits):
    """
    `NormalUnits` for the bound by one-dimensional quadrature with a predictor that is linear in theta. The same steps, faster:

        S^-1 = I - sum_k E_q[l_k''] c_k c_k'         m <- m + S (sum_k E_q[l_k'] c_k - m)

    A linear predictor eta_k = o_k + c_k' z is normal under q. With F_k(mean, var) = E_q[l_k(eta_k)], E_q[l_k'] = dF_k / dmean and
    E_q[l_k''] = 2 dF_k / dvar (theorems of Bonnet and Price), so one reverse pass through the quadrature gives both.
    """

    def __init__(self, prob: _Variational, how: Dict[str, Any]):
        """`how`: from `_setup_1d()`."""
        super().__init__(prob, how["loss"], how["chunks"], how["se"] == "schur")
        self.rule = how.get("rule_1d") or gh_1d(prob.eng.n_points, prob.device)

    def _linear(self, env: Dict[str, torch.Tensor], idx: Any) -> List[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]]:
        """(what the likelihood reads, o [B, K], c [B, K, d]) of each outcome."""
        eng, d = self.prob.eng, self.prob.d_theta
        B = self.prob.n_units if idx is None else len(range(*idx.indices(self.prob.n_units)))
        zero, eye = torch.zeros((B, d), device=eng.device), torch.eye(d, device=eng.device).expand(B, d, d)
        points = eng._build_l1_cont_tensors(_axis_points(zero, eye), env, unit_idx=idx)
        out = []
        for ov in eng.outcomes:
            pk = eng.outcome_packs[ov["name"]]
            own = {**{k: v for k, v in env.items() if k not in pk["env"]}, **pk["env"]}
            mask = pk["mask"]
            if idx is not None:
                own = {k: v[idx] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == eng.n_units else v for k, v in own.items()}
                mask = mask[idx]
            eta, extra = eng._eval_outcome_asts(pk, own, points, B)
            o = eta[:, 0]
            c = (eta[:, 1:] - eta[:, :1]).transpose(1, 2)
            out.append(({"ov": ov, "y": own[ov["name"]], "mask": mask, "extra": extra}, o, c * mask[:, 0].unsqueeze(2)))
        return out

    def _solve(self, psi: torch.Tensor, idx: Any, tol: float = 1e-8, max_iter: int = 200) -> bool:
        part = slice(None) if idx is None else idx
        m, S, eye = self.m[part], self.S[part], torch.eye(self.prob.d_theta, device=self.prob.device)
        with torch.no_grad():
            lines = self._linear(self.prob.eng._unpack_env(psi[: self.prob.q_u], psi[self.prob.q_u :])[0], idx)
        at = torch.arange(len(m), device=m.device)  # the units that still move; the others leave
        done_m, done_S, worst = m.clone(), S.clone(), 0.0
        rate, last = torch.ones((len(m), 1), device=m.device), None
        for it in range(max_iter):
            P, g = eye.expand(len(m), -1, -1).clone(), -m
            for read, o, c in lines:
                mean = (o + torch.einsum("bkd,bd->bk", c, m)).unsqueeze(1).requires_grad_()
                var = torch.einsum("bkd,bde,bke->bk", c, S, c).unsqueeze(1).requires_grad_()
                F = _expected_loglik({**read, "eta_mean": mean, "eta_sd": torch.sqrt(var + 1e-16)}, *self.rule).sum()
                d_mean, d_var = (x[:, 0] for x in torch.autograd.grad(F, (mean, var)))
                g = g + torch.einsum("bk,bkd->bd", d_mean, c)
                P = P - torch.einsum("bk,bkd,bke->bde", 2.0 * d_var, c, c)
            full, bad = _spread(P)
            step = torch.einsum("bij,bj->bi", full, g)
            new = full if self.prob.full_cov else torch.diag_embed(1.0 / torch.diagonal(P, dim1=1, dim2=2).clamp(min=0.1))
            size = torch.maximum(step.abs().amax(dim=1), (new - S).abs().amax(dim=(1, 2))).unsqueeze(1)
            rate, last = _relax(rate, last, step, new - S)
            m, S = m + rate * step, S + rate.unsqueeze(2) * (new - S)
            self.steps += 1
            moving = (size[:, 0] >= tol) | (bad > 0)
            n = int(moving.sum())
            if n < 0.8 * len(m) or it == max_iter - 1:
                done_m[at], done_S[at] = m, S
                if n == 0:
                    break
                worst = max(float(size[moving].max()), float("inf") if bool(bad.any()) else 0.0)
                part_of = lambda v: v[moving] if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[0] == len(moving) else v
                lines = [({k: {n: part_of(v) for n, v in x.items()} if k == "extra" else part_of(x) for k, x in read.items()}, o[moving], c[moving]) for read, o, c in lines]
                at, m, S, rate, last = at[moving], m[moving], S[moving], rate[moving], last[moving]
        self.m[part], self.S[part] = done_m, done_S
        return n == 0 or worst < 1e-5


def solve_gvaq(
    eng: GLLVAMPyTorchEngine, max_iter: Optional[int] = None, draws: int = 1000, seed: int = 1, cov: str = "auto", se: str = "auto",
) -> FitResult:
    """
    Gaussian variational approximation, solved one layer at a time: natural gradient steps give the normal distribution of each
    unit for a given psi (`NormalUnits`), and `settle()` finds psi. The gradient holds q (the envelope theorem).

    Any d_theta, for predictors that are linear in the latents.
    """
    prob, _, how = _setup_1d(eng, "full" if cov == "auto" and eng.d_theta > 1 else cov, seed, se)
    units = LinearUnits(prob, how)
    psi, fit, H = settle(units, prob._start()[0], max_iter or 500)
    if H is not None:
        how["curvature"] = (H, units.meta)
    phi = units(psi)
    return prob._finish(
        psi, phi, -fit["loss"], fit["converged"] and units.solved, draws,
        {
            "rule": "gh", "objective": "gvaq", "optimizer": "natural gradient", "n_points": eng.n_points, "inner_steps": units.steps,
            **{k: fit[k] for k in ("nit", "max_iter_used", "hit_max_iter", "max_grad", "saddles_left", "min_curvature", "newton_decrease", "distance_sd") if k in fit},
        },
        **how,
    )


def solve_amvi(
    eng: GLLVAMPyTorchEngine, hidden: int, max_iter: int, batch_size: int, lr: float, polish: int, draws: int, seed: int,
    cov: str, se: str, pretrain_dtype: str,
) -> FitResult:
    """
    Amortized variational inference: one network reads the responses of a unit and returns its (mu_i, log sd_i, L_i).
    Adam trains it on the bound of `solve_gvaq()`; then phi is free for `polish` iterations of L-BFGS-B.
    """
    prob, bound, how = _setup_1d(eng, cov, seed, se)
    dtype = _resolve_pretrain_dtype(pretrain_dtype, eng.device)
    torch.manual_seed(prob.seed)  # the starting weights of the network
    X = _build_encoder_features(eng).to(dtype)
    width = hidden
    encoder = nn.Sequential(
        nn.Linear(X.shape[1], width, dtype=dtype), nn.LayerNorm(width, dtype=dtype), nn.SiLU(),
        nn.Linear(width, width, dtype=dtype), nn.LayerNorm(width, dtype=dtype), nn.SiLU(),
        nn.Linear(width, prob.r_phi, dtype=dtype),
    ).to(eng.device)
    psi, phi = prob._start()
    with torch.no_grad():
        encoder[-1].weight.mul_(0.05)
        encoder[-1].bias.copy_(prob._tensor(phi[0]))
    forward, _ = maybe_compile(encoder, enabled=eng.use_compile, dynamic=True)

    psi, _ = prob._adam(
        bound, psi, lambda idx: forward(X if idx is None else X[idx]), list(encoder.parameters()),
        max_iter, batch_size, lr, lr_end=0.05, weight_decay=1e-4,
    )
    with torch.no_grad():
        phi = encoder(X).to(torch.float64).cpu().numpy()
    amortized = log_evidence = -prob._value_and_grad(how["loss"], psi, phi, how["chunks"])[0]
    if polish > 0:
        fit = prob._lbfgs(how["loss"], psi, phi, polish, how["chunks"], maxcor=10)
        psi, phi, log_evidence = fit["psi"], fit["phi"], -fit["loss"]
    return prob._finish(
        psi, phi, log_evidence, np.isfinite(log_evidence), draws,
        {
            "rule": "gh", "objective": "gvaq", "optimizer": "adam+lbfgs", "n_points": eng.n_points, "amortized": True,
            "hidden": width, "encoder_params": sum(p.numel() for p in encoder.parameters()),
            "free_vi_params": eng.n_units * prob.r_phi, "elbo_amortized": amortized, "amortization_gap": log_evidence - amortized,
            "pretrain_dtype": str(dtype).replace("torch.", ""),
        },
        **how,
    )
