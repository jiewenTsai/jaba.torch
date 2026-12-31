"""
Public Plugin SDK for `pyjaba` / `jaba.torch` custom PyTorch solvers.

External `.py` plugins (loaded via `jaba.torch::register_torch_solver()` or
`jaba.torch::torch_solver()`) import clean, stable helpers from here instead of
touching private `_underscore` internals of `jaba_py.engine`.

Example
-------
    from jaba_py.plugin import (
        solver, gh_1d, phi_dim, unpack_variational,
        elbo_1d_gh, schur_vcov, unit_scores, pack_fit_result,
    )

    @solver("my_solver")
    def solve_mine(eng, max_iter=200, draws=1000, seed=1):
        ...

Four complete plugins, from one line to a neural encoder: examples/plugins/.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .ast_eval import eval_ast
from .ops import _LOG_2PI
from .engine import FitResult, GLLVAMPyTorchEngine, SOLVER_REGISTRY, register_solver
from .marginal import Marginal, Units
from .solvers_cvb import HyperLayer, NormalLayer
from .solvers_vi import (
    Layer,
    LinearUnits,
    NormalUnits,
    _setup_1d,
    minimise,
    settle,
    _Variational,
    _build_encoder_features,
    _compute_schur_vcov,
    _is_eta_affine_in_theta,
    adaptive_max_iter,
    elbo_1d_gh,
    gh_1d,
    kl_neg_gaussian,
    linear_predictor_moments,
    pack_fit_result,
    phi_dim,
    unit_scores,
    unpack_variational,
)

# Clean public alias for decorator registration
solver = register_solver


def unpack_params(
    eng: GLLVAMPyTorchEngine,
    psi_or_u: torch.Tensor,
    h_t: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Map unconstrained parameters into natural-scale tensors plus log-priors:
        param_env, log_prior_u, log_prior_h = unpack_params(eng, psi_t)
    or:
        param_env, log_prior_u, log_prior_h = unpack_params(eng, u_t, h_t)
    """
    if h_t is None:
        u_t = psi_or_u[: eng.q_u]
        h_v = psi_or_u[eng.q_u :]
    else:
        u_t = psi_or_u
        h_v = h_t
    return eng._unpack_env(u_t, h_v)


def unit_log_joint(
    eng: GLLVAMPyTorchEngine,
    z: torch.Tensor,
    param_env: Dict[str, torch.Tensor],
    unit_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluate per-unit log p(y_i | theta_i(z), u) + log N(z; 0, I) on whitened z [B, S, d_theta]."""
    return eng._unit_log_joint_cont(z, param_env, unit_idx=unit_idx)


def layer1_cov_cholesky(
    eng: GLLVAMPyTorchEngine,
    param_env: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Return lower-triangular Cholesky factor L_R [d_theta, d_theta] of Layer 1 covariance (or I)."""
    if eng.l1_cont and eng.l1_cont[0].get("cov_ast") is not None:
        cov = eval_ast(eng.l1_cont[0]["cov_ast"], param_env, context="param", device=eng.device)
        eye = torch.eye(eng.d_theta, dtype=torch.float64, device=eng.device)
        return torch.linalg.cholesky(0.5 * (cov + cov.T) + 1e-9 * eye)
    return torch.eye(eng.d_theta, dtype=torch.float64, device=eng.device)


def schur_vcov(
    eng: GLLVAMPyTorchEngine,
    neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    psi_hat: np.ndarray,
    phi_hat: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute exact batched Schur-complement (LRVB) draws (draws_u, draws_h, meta)."""
    x, meta = _compute_schur_vcov(eng, _whole(neg_obj_fn), psi_hat, phi_hat, draws, rng, chunked=False)
    return x[:, : eng.q_u], x[:, eng.q_u :], meta


def _whole(neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> Callable[..., torch.Tensor]:
    """An objective of (psi, phi) has all units and the prior in one piece."""
    return lambda psi, phi, unit_idx, prior: neg_obj_fn(psi, phi)


class VariationalContext:
    """
    High-level evaluation context passed to Tier-1 `@variational_objective` functions
    and returned by `VariationalProblem.eval_context(psi, phi)`.

    Exposes model parameters, unpacked Gaussian q_i(z_i), exact -KL, affine linear-predictor
    moments, 1D-GH ELBO, and reparameterized z samples without requiring engine internals.
    """

    def __init__(
        self,
        eng: GLLVAMPyTorchEngine,
        psi_t: torch.Tensor,
        phi_t: torch.Tensor,
        full_cov: bool,
        unit_idx: Optional[torch.Tensor] = None,
        torch_gen: Optional[torch.Generator] = None,
        crn_cache: Optional[Dict[Any, torch.Tensor]] = None,
        gh_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        q: Optional[Callable[[torch.Tensor], torch.distributions.Distribution]] = None,
        seed: int = 1,
    ) -> None:
        self.eng = eng
        self.device = eng.device
        self.d_theta = eng.d_theta
        self.full_cov = bool(full_cov)
        self.unit_idx = unit_idx
        self.n_units = int(phi_t.shape[0])
        self._gen = torch_gen
        self._crn_cache = crn_cache
        self._gh_cache = gh_cache if gh_cache is not None else {}
        self._n_samples = 0

        self.params, self.log_prior_u, self.log_prior_h = unpack_params(eng, psi_t)
        self.log_prior = self.log_prior_u + self.log_prior_h
        self.q, self.seed = None if q is None else _own_q(q, phi_t, eng.d_theta), int(seed)
        if q is None:
            self.mu, self.log_sd, self.L = unpack_variational(phi_t, eng.d_theta, self.full_cov)
            self.kl_neg = kl_neg_gaussian(self.mu, self.log_sd, self.L)
            self.entropy = 0.5 * float(eng.d_theta) * (1.0 + _LOG_2PI) + self.log_sd.sum(dim=1)
        self.has_obs = eng.has_obs_unit[unit_idx] if unit_idx is not None else eng.has_obs_unit

    def __getattr__(self, name: str) -> Any:
        if name in ("mu", "log_sd", "L", "kl_neg", "entropy"):
            raise AttributeError(f"ctx.{name} belongs to a normal q. With a q of your own use z, log_q = ctx.sample_z(K, return_log_q=True).")
        raise AttributeError(name)

    def sample_z(self, K: int = 16, return_log_q: bool = False):
        """
        Draw reparameterized whitened samples z ~ q(z) of shape [B, K, d_theta].
        Set `return_log_q=True` to receive `(z, log_q)` where `log_q` has shape [B, K] (for IWAE).
        """
        K_i = max(1, int(K))
        if self.q is not None:
            self._n_samples += 1
            z = _draw(self.q, K_i, 1000 * self.seed + self._n_samples, self.device)
            return (z.transpose(0, 1), self.q.log_prob(z).transpose(0, 1)) if return_log_q else z.transpose(0, 1)
        shape = (self.n_units, K_i, self.d_theta)
        if self._crn_cache is not None:
            key = ("eps", shape, self._n_samples)  # each call in one objective has its own draws
            self._n_samples += 1
            eps = self._crn_cache.get(key)
            if eps is None:
                eps = torch.randn(shape, generator=self._gen, dtype=torch.float64, device=self.device)
                self._crn_cache[key] = eps
        else:
            eps = torch.randn(shape, generator=self._gen, dtype=torch.float64, device=self.device)
        z = self.mu.unsqueeze(1) + torch.einsum("bij,bkj->bki", self.L, eps)
        if not return_log_q:
            return z
        log_q = -0.5 * (eps ** 2).sum(dim=2) - self.log_sd.sum(dim=1, keepdim=True) - 0.5 * float(self.d_theta) * _LOG_2PI
        return z, log_q

    def log_joint(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate log p(y_i | theta_i(z), u) + log N(z; 0, I) of shape [B, S]. Pair with `+ ctx.entropy`."""
        return unit_log_joint(self.eng, z, self.params, unit_idx=self.unit_idx)

    def log_lik(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate observation log-likelihood log p(y_i | theta_i(z), u) of shape [B, S]. Pair with `+ ctx.kl_neg`."""
        log_pz = -0.5 * (z ** 2).sum(dim=2) - 0.5 * float(self.d_theta) * _LOG_2PI
        return self.log_joint(z) - log_pz

    def elbo_1d_gh(self) -> torch.Tensor:
        """Gaussian ELBO of each unit [B], by one-dimensional quadrature with the `n_points` of the fit."""
        if not self._gh_cache and not _is_eta_affine_in_theta(self.eng):
            raise ValueError("elbo_1d_gh() needs a predictor that is linear in the latents; use sample_z() and log_joint().")
        pts = self.eng.n_points
        pair = self._gh_cache.get(pts)
        if pair is None:
            pair = gh_1d(pts, device=self.device)
            self._gh_cache[pts] = pair
        return elbo_1d_gh(
            self.eng, self.mu, self.log_sd, self.L, self.params, pair[0], pair[1],
            unit_idx=self.unit_idx,
        )

    def eta_moments(self) -> List[Dict[str, Any]]:
        """Exact Gaussian moments (eta_mean, eta_var, eta_sd, y, mask, extra) per outcome."""
        return linear_predictor_moments(self.eng, self.mu, self.L, self.params, unit_idx=self.unit_idx)

    def cov_cholesky(self) -> torch.Tensor:
        """Lower-triangular Cholesky factor L_R [d_theta, d_theta] of Layer 1 covariance."""
        return layer1_cov_cholesky(self.eng, self.params)

    def sum_observed(self, unit_vals: torch.Tensor, include_prior: bool = True) -> torch.Tensor:
        """Sum per-unit scalar values over observed units, optionally adding log_prior."""
        tot = torch.where(self.has_obs, unit_vals, torch.zeros_like(unit_vals)).sum()
        return tot + self.log_prior if include_prior else tot


def _own_q(q: Callable[[torch.Tensor], Any], phi: torch.Tensor, d: int) -> torch.distributions.Distribution:
    """The distribution of theta that a plugin gives: one for each unit, over [d_theta] numbers."""
    dist = q(phi)
    if not isinstance(dist, torch.distributions.Distribution) or not dist.has_rsample:
        raise TypeError("q(phi) must return a torch.distributions.Distribution that has rsample(), such as TransformedDistribution.")
    if dist.batch_shape == (len(phi), d) and dist.event_shape == ():
        dist = torch.distributions.Independent(dist, 1)
    if (dist.batch_shape, dist.event_shape) != ((len(phi),), (d,)):
        raise ValueError(
            f"q(phi) has batch_shape {tuple(dist.batch_shape)} and event_shape {tuple(dist.event_shape)}; "
            f"for {len(phi)} units and {d} latent dimension(s) they must be ({len(phi)},) and ({d},), or ({len(phi)}, {d}) and ()."
        )
    return dist


def _has_quantiles(dist: torch.distributions.Distribution) -> bool:
    if isinstance(dist, torch.distributions.TransformedDistribution):
        return _has_quantiles(dist.base_dist)
    return type(dist).icdf is not torch.distributions.Distribution.icdf


def _draw(q: torch.distributions.Distribution, K: int, seed: int, device: Any) -> torch.Tensor:
    """K draws [K, N, d], the same for the same seed. With quantiles they are evenly spread points, which need a far smaller K."""
    N, d = q.batch_shape[0], q.event_shape[0]
    if isinstance(q, torch.distributions.Independent) and _has_quantiles(q.base_dist):
        shift = torch.rand(d, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        # A lattice with a random shift; in one dimension, the middles of K equal parts
        step = torch.tensor([1.0 / math.sqrt(p) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)], dtype=torch.float64)[torch.arange(d) % 10]
        k = torch.arange(K, dtype=torch.float64).unsqueeze(1)
        u = (k + 0.5) / K if d == 1 else torch.remainder(k * step + shift, 1.0)
        return q.base_dist.icdf(u.clamp(1e-9, 1.0 - 1e-9).unsqueeze(1).expand(K, N, d).to(device))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return q.rsample((K,))


def _array(x: Any) -> np.ndarray:
    return np.array(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x, dtype=np.float64)


class VariationalProblem(_Variational):
    """
    Simplified Tier-2 helper for custom optimization loops (Adam, two-stage IW-GVEM)
    and custom PyTorch neural encoders (amortized VI / flows).

    Eliminates manual phi slicing, autograd L-BFGS glue, unit-score extraction, and FitResult packing.
    """

    def __init__(
        self, eng: GLLVAMPyTorchEngine, cov: str = "auto", seed: int = 1,
        q: Optional[Callable[[torch.Tensor], torch.distributions.Distribution]] = None, n_phi: int = 0,
    ) -> None:
        """`q(phi)`: a distribution of your own for theta, from `n_phi` free numbers for each unit [N, n_phi]. They start at 0."""
        super().__init__(eng, "VariationalProblem", cov, seed)
        self.q = q
        if q is not None:
            if int(n_phi) < 1:
                raise ValueError("Say how many numbers q needs for each unit: n_phi = ...")
            self.r_phi = int(n_phi)
            _own_q(q, torch.zeros((eng.n_units, self.r_phi), dtype=torch.float64, device=eng.device), eng.d_theta)
        self._gh_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _start(self, log_sd: float = -0.35) -> Tuple[np.ndarray, np.ndarray]:
        if self.q is None:
            return super()._start(log_sd)
        return np.concatenate(self.eng._smart_init()), np.zeros((self.n_units, self.r_phi))

    def _own_scores(self, psi: np.ndarray, phi: np.ndarray, K: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and sd of the latents of each unit on their own scale, from draws of your q."""
        with torch.no_grad():
            ctx = self.eval_context(self._tensor(psi), self._tensor(phi))
            t = self.eng._build_l1_cont_tensors(ctx.sample_z(K), ctx.params)
            t = torch.cat([t[sc["var"]] for sc in self.eng.l1_cont], dim=-1)
        return t.mean(dim=1).cpu().numpy(), t.std(dim=1).cpu().numpy()

    def adaptive_max_iter(self) -> int:
        return adaptive_max_iter(self.eng, self.full_cov)

    def init_psi(self, requires_grad: bool = True) -> torch.Tensor:
        return self._tensor(self._start()[0]).requires_grad_(requires_grad)

    def init_phi(self, requires_grad: bool = True) -> torch.Tensor:
        return self._tensor(self._start()[1]).requires_grad_(requires_grad)

    def init_tensors(self, requires_grad: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.init_psi(requires_grad=requires_grad), self.init_phi(requires_grad=requires_grad)

    def encoder_features(self) -> torch.Tensor:
        """Standardized per-unit observation feature matrix [N, D_in] for PyTorch nn.Module encoders."""
        return _build_encoder_features(self.eng)

    def eval_context(
        self,
        psi_t: torch.Tensor,
        phi_t: torch.Tensor,
        unit_idx: Optional[torch.Tensor] = None,
        crn_cache: Optional[Dict[Any, torch.Tensor]] = None,
    ) -> VariationalContext:
        return VariationalContext(
            self.eng, psi_t, phi_t, self.full_cov,
            unit_idx=unit_idx, torch_gen=self.torch_gen,
            crn_cache=crn_cache, gh_cache=self._gh_cache, q=self.q, seed=self.seed,
        )

    def normal_units(self, neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], curvature: bool = True) -> NormalUnits:
        """The layer of theta: a normal distribution for each unit, by natural gradient steps on your objective.

        It is what `settle()` needs: value, gradient and curvature in psi, the units solved at every psi. `layer(psi)` gives phi.
        The objective must be a sum over the units, and have a maximum in the mean and covariance of each.
        """
        return NormalUnits(self, _whole(neg_obj_fn), curvature=curvature)

    def linear_units(self, se: str = "schur") -> LinearUnits:
        """`normal_units()` for `ctx.elbo_1d_gh()` with a linear predictor, faster: it knows the form of that objective."""
        return LinearUnits(self, _setup_1d(self.eng, "full" if self.full_cov else "diag", self.seed, se)[2])

    def settle(
        self, layer: Any, psi_init: Optional[Any] = None, max_iter: Optional[int] = None, search: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """The optimiser: natural gradient steps in psi on a layer, off saddle points, until the distance to the optimum is 0.

        `layer` is `normal_units()`, or a `Layer` of your own. `search(value_grad, x, max_iter)` takes the place of L-BFGS-B
        between two curvatures; it returns (x, info) as `minimise()` does.
        """
        psi, fit, H = settle(layer, self._start()[0] if psi_init is None else _array(psi_init), max_iter or 500, search)
        out = {**fit, "psi": psi, "curvature": H}
        if isinstance(layer, NormalUnits):
            out.update(phi=layer(psi), converged=bool(fit["converged"] and layer.solved), inner_steps=layer.steps)
        return out

    def minimize_lbfgs(
        self,
        neg_obj_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        psi_init: Optional[Any] = None,
        phi_init: Optional[Any] = None,
        max_iter: Optional[int] = None,
        ftol: float = 1e-11,
        gtol: float = 1e-5,
        maxcor: int = 20,
    ) -> Dict[str, Any]:
        """Run joint SciPy L-BFGS-B over (psi, phi) using PyTorch autograd."""
        psi, phi = (x0 if x is None else _array(x) for x, x0 in zip((psi_init, phi_init), self._start()))
        return self._lbfgs(_whole(neg_obj_fn), psi, phi, max_iter, ftol=ftol, gtol=gtol, maxcor=maxcor)

    def finish(
        self,
        psi: Any,
        phi: Any,
        log_evidence: float,
        converged: Optional[bool] = None,
        se: str = "schur",
        neg_obj_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        draws: int = 1000,
        diagnostics: Optional[Dict[str, Any]] = None,
        curvature: Optional[np.ndarray] = None,
    ) -> FitResult:
        """Person scores and a complete FitResult. Standard errors come from `curvature` in psi, for example that of `settle()`, or
        with `se="schur"` from `neg_obj_fn`; without either they are NaN. Say whether the search `converged`."""
        if converged is None:
            raise TypeError("finish(): say converged = True or False, for example fit['converged'] of settle().")
        if se not in ("schur", "none"):
            raise ValueError(f"finish(): se is 'schur' or 'none' (got {se!r}).")
        if _array(phi).size != self.eng.n_units * self.r_phi:
            raise ValueError(f"finish(): phi has {_array(phi).size} numbers; the distribution of each of {self.eng.n_units} units has {self.r_phi} per unit.")
        units = None if self.q is None else self._own_scores(_array(psi), _array(phi))
        if curvature is not None:
            return self._finish(
                _array(psi), _array(phi), log_evidence, converged, draws, diagnostics or {}, se="schur", curvature=(curvature, {"se_method": "given"}), units=units,
            )
        schur = se == "schur" and neg_obj_fn is not None
        return self._finish(
            _array(psi), _array(phi), log_evidence, converged, draws, diagnostics or {},
            se="schur" if schur else "none", loss=_whole(neg_obj_fn), chunked=False, units=units,
        )


def variational_objective(
    name: str,
    se: str = "schur",
    use_prior: bool = True,
    cov: str = "auto",
    ridge: float = 0.0,
    optimizer: Optional[str] = None,
    q: Optional[Callable[[torch.Tensor], torch.distributions.Distribution]] = None,
    n_phi: int = 0,
) -> Callable:
    """
    Tier-1 decorator: write ONLY the per-unit variational objective `fn(ctx, ...) -> Tensor[N]`.
    Automatically handles initialization, full-Cholesky q_i packing, the optimisation,
    exact batched Schur-complement SEs, person scores, and FitResult packaging.

    `optimizer`: "natural" solves each unit, then takes natural gradient steps in the parameters (`normal_units()` and
    `settle()`). "lbfgs" searches over everything together, for an objective that has no maximum in the distribution of a unit.

    `q`: a distribution of your own for theta in place of the normal one. `q(phi)` takes `n_phi` free numbers for each unit, a tensor
    [N, n_phi] that starts at 0, and returns a `torch.distributions` object. The objective then uses `ctx.sample_z(K, return_log_q=True)`,
    and the search is "lbfgs". The draws are the same at every step of the search. When `torch.distributions` has the quantiles of q
    (`icdf()`), they are evenly spread points and K = 64 is enough; otherwise they are random, and need a large K.

    Example
    -------
        from jaba_py.plugin import variational_objective

        @variational_objective("my_mc_elbo", se="schur")
        def my_elbo(ctx, K=16):
            z = ctx.sample_z(K)
            return ctx.log_lik(z).mean(dim=1) + ctx.kl_neg
    """
    default_se = str(se)
    default_use_prior = bool(use_prior)
    default_cov = str(cov)
    default_ridge = float(ridge)
    default_optimizer = str(optimizer or ("natural" if q is None else "lbfgs"))

    def _decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        fn_param_names = [
            p.name for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        user_arg_names = set(fn_param_names[1:]) if fn_param_names else set()
        taken = sorted(user_arg_names & {"max_iter", "draws", "seed", "cov", "se", "use_prior", "ridge", "optimizer"})
        if taken:
            raise TypeError(f"{name}(): the fit has an argument `{taken[0]}` of its own; give that of your objective another name.")

        def _wrapped_solver(
            eng: GLLVAMPyTorchEngine,
            max_iter: Optional[int] = None,
            draws: int = 1000,
            seed: int = 1,
            **kwargs: Any,
        ) -> FitResult:
            unknown = sorted(set(kwargs) - user_arg_names - {"cov", "se", "use_prior", "ridge", "optimizer"})
            if unknown:
                raise TypeError(f"{name}(): unknown argument `{unknown[0]}`")
            cov_in = kwargs.get("cov")
            cov_use = default_cov if (cov_in is None or str(cov_in) == "auto") else str(cov_in)
            se_in = kwargs.get("se")
            se_use = default_se if (se_in is None or str(se_in) == "auto") else str(se_in)
            prior_use = bool(kwargs.get("use_prior", default_use_prior))
            ridge_use = float(kwargs.get("ridge", default_ridge))

            prob = VariationalProblem(eng, cov=cov_use, seed=int(seed), q=q, n_phi=n_phi)
            crn_cache: Dict[Any, torch.Tensor] = {}
            fn_kwargs = {k: kwargs[k] for k in user_arg_names if k in kwargs}

            def neg_obj(psi_t: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
                ctx = prob.eval_context(psi_t, phi_t, crn_cache=crn_cache)
                u_vals = fn(ctx, **fn_kwargs)
                obj = ctx.sum_observed(u_vals, include_prior=prior_use)
                if ridge_use > 0.0:
                    obj = obj - ridge_use * (psi_t ** 2).sum()
                return -obj

            how = str(kwargs.get("optimizer", default_optimizer))
            if how == "natural" and q is not None:
                raise ValueError(f"{name}(): natural gradient steps are for a normal q; use optimizer = 'lbfgs'.")
            if how == "natural":
                opt_res = prob.settle(prob.normal_units(neg_obj), max_iter=max_iter)
            elif how == "lbfgs":
                opt_res = prob.minimize_lbfgs(neg_obj, max_iter=max_iter)
            else:
                raise ValueError(f"{name}(): `optimizer` is 'natural' or 'lbfgs'.")
            value = -opt_res["loss"]
            if q is not None:  # on new draws: the numbers of each unit fit the error of the draws of the search
                prob.seed += 1
                with torch.no_grad():
                    value = -float(neg_obj(prob._tensor(opt_res["psi"]), prob._tensor(opt_res["phi"])))
                prob.seed -= 1
            return prob.finish(
                opt_res["psi"], opt_res["phi"],
                log_evidence=value,
                converged=opt_res["converged"],
                se=se_use,
                neg_obj_fn=neg_obj if se_use == "schur" else None,
                draws=int(draws),
                diagnostics={
                    "method": name,
                    "optimizer": how,
                    **{k: opt_res[k] for k in ("distance_sd", "inner_steps") if k in opt_res},
                    "nit": opt_res["nit"],
                    "max_iter_used": opt_res["max_iter_used"],
                    "hit_max_iter": opt_res["hit_max_iter"],
                    "max_grad": opt_res["max_grad"],
                    "use_prior": prior_use,
                },
            )

        register_solver(name)(_wrapped_solver)
        return fn

    return _decorator


__all__ = [
    "FitResult",
    "GLLVAMPyTorchEngine",
    "HyperLayer",
    "Layer",
    "LinearUnits",
    "Marginal",
    "NormalLayer",
    "NormalUnits",
    "SOLVER_REGISTRY",
    "Units",
    "VariationalContext",
    "VariationalProblem",
    "adaptive_max_iter",
    "elbo_1d_gh",
    "gh_1d",
    "kl_neg_gaussian",
    "layer1_cov_cholesky",
    "linear_predictor_moments",
    "minimise",
    "pack_fit_result",
    "phi_dim",
    "register_solver",
    "schur_vcov",
    "settle",
    "solver",
    "unit_log_joint",
    "unit_scores",
    "unpack_params",
    "unpack_variational",
    "variational_objective",
]
