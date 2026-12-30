"""How the parameters of a model make the rows of the core (`core.py`), and the chain rule back to them.

The predictor must be linear in the latent variables, its other arguments must not read them, and all units must share the nodes
(`shared_nodes.py`). A row is what the responses to one item read. Everything is read from the expressions and the index columns.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .core import Core, node_sums, slopes
from .ops import compiled_kernels
from .sparse_hess import grad_rows

CHUNK = 1_000_000  # units x nodes x columns at a time
FAMILIES = ("bernoulli", "bern", "ordered_logistic", "ordlogit")


class Rows:
    """The rows of one outcome: `numbers(u, h)` gives (c, o, x), and the core works on them."""

    def __init__(self, eng: Any, nodes: Any, first: np.ndarray, row: np.ndarray, ov: Dict[str, Any]):
        self.eng, self.nodes, self.ov = eng, nodes, ov
        pk = nodes.packs[ov["name"]]
        at = torch.as_tensor(first, device=eng.device)
        env = {k: v[:, :, at] if v.ndim >= 3 and v.shape[2] == len(row) else v for k, v in pk["env"].items()}
        self.pack = {**pk, "env": env, "mask": pk["mask"][:, :, at]}
        self.row = torch.as_tensor(row, device=eng.device)
        self.y = pk["env"][ov["name"]].reshape(-1).to(torch.float64)
        self.n_rows = len(first)
        # Units with the same responses have the same likelihood: one of them is enough
        W = torch.zeros((eng.n_units, len(row) + 1), device=eng.device)
        W.scatter_add_(1, torch.where(nodes.cells < 0, len(row), nodes.cells).to(torch.long), torch.ones(nodes.cells.shape, device=eng.device))
        self.W, weight = torch.unique(W[eng.has_obs_unit, :-1], dim=0, return_counts=True)
        self.weight = weight.to(torch.float64)
        self._reduce()
        self.core: Optional[Core] = None
        self.use: Optional[torch.Tensor] = None
        self.parts: List[Tuple[torch.Tensor, ...]] = []
        self.last: Optional[Tuple[Any, np.ndarray]] = None  # the Hessian at the last point

    def _reduce(self) -> None:
        """W = V E with fewer columns: when every unit has a row once, its last cell is 1 minus the others."""
        M, own = len(self.row), torch.nn.functional.one_hot(self.row, self.n_rows).to(torch.float64)
        self.own, once = own, ((self.W @ own) == 1.0).all(dim=0)
        last = torch.stack([torch.nonzero(self.row == i)[-1, 0] for i in range(self.n_rows)])
        drop = torch.zeros(M, dtype=torch.bool, device=self.W.device)
        drop[last[once]] = True
        keep = torch.nonzero(~drop).reshape(-1)
        self.V = torch.cat([torch.ones_like(self.W[:, :1]), self.W[:, keep]], dim=1)
        self.E = torch.zeros((1 + len(keep), M), device=self.W.device)
        self.E[1 + torch.arange(len(keep)), keep] = 1.0
        self.E[0, drop] = 1.0
        self.E[1:, drop] = -(self.row[keep].unsqueeze(1) == self.row[drop]).to(torch.float64)

    @staticmethod
    def build(eng: Any) -> Optional["Rows"]:
        """None when the core does not cover the model."""
        from .solvers_vi import _is_eta_affine_in_theta  # it imports the engine

        nodes = eng._shared
        if nodes is None or eng.d_theta == 0 or eng.l1_disc or len(eng.outcomes) != 1 or eng.q_u + eng.dim_h == 0:
            return None
        ov = eng.outcomes[0]
        if ov["dist"] not in FAMILIES or (ov["dist"] in ("bernoulli", "bern") and ov["link"] == "identity") or not _is_eta_affine_in_theta(eng):
            return None
        _, first, row = np.unique(nodes.reads[ov["name"]], axis=0, return_index=True, return_inverse=True)
        return Rows(eng, nodes, first, row.reshape(-1), ov)

    def numbers(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """([P, I]: slopes, intercept, other arguments of each row; the log prior) for x = (u, h)."""
        eng, d = self.eng, self.eng.d_theta
        env, lp_u, lp_h = eng._unpack_env(x[: eng.q_u], x[eng.q_u :])
        axis = torch.cat([torch.zeros((1, d), device=eng.device), torch.eye(d, device=eng.device)]).unsqueeze(0)
        own = {**{k: v for k, v in env.items() if k not in self.pack["env"]}, **self.pack["env"]}
        eta, extra = eng._eval_outcome_asts(self.pack, own, eng._build_l1_cont_tensors(axis, env), 1)
        eta = eta[0].expand(d + 1, self.n_rows)
        parts, layout = [eta[1:] - eta[:1], eta[:1]], []
        for name in sorted(extra):
            v = extra[name]
            wide = name == "cut"
            v = v.reshape(-1, v.shape[-1]) if wide else v.reshape(-1, 1)
            parts.append(v.expand(self.n_rows, v.shape[1]).T)
            layout.append((name, v.shape[1] if wide else 0))
        if self.core is None:
            self.core = Core(self.ov["dist"], self.ov["link"], tuple(layout))
        return torch.cat(parts), lp_u + lp_h

    def _split(self, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.eng.d_theta
        return n[:d].T, n[d], n[d + 1 :].T

    def _place(self, x: torch.Tensor) -> None:
        """The units in chunks of neighbours, each with the nodes that hold more than 1e-15 of one of them. Done anew at every x."""
        if self.use is None:  # the numbers that the parameters move at all; the others stay out of the products
            J = torch.func.jacfwd(lambda x: self.numbers(x)[0].reshape(-1))(x)
            self.use = torch.nonzero((J != 0).any(dim=1)).reshape(-1)
        z, log_w = self.nodes.z[0], self.nodes.log_w
        r = torch.softmax(self.W @ self._tables(x)[0].T + log_w, dim=1)
        order = torch.argsort((r @ z)[:, 0])
        size = max(32, CHUNK // (len(log_w) * self.V.shape[1]))
        self.parts = [(i, torch.nonzero((r[i] > 1e-15).any(dim=0)).reshape(-1)) for i in order.split(size)]

    def _tables(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.core.table(*self._split(self.numbers(x)[0]), self.y, self.row, self.nodes.z[0])

    def _units(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-likelihood, expected score and Hessian, both in the numbers of the rows."""
        T, G, F = self._tables(x)
        A = slopes(G, self.row, self.use, self.n_rows)
        B, log_w = A @ self.E.T, self.nodes.log_w
        ll, counts, score, mean2, second = 0.0, torch.zeros_like(T), 0.0, 0.0, torch.zeros((len(log_w),) + (self.V.shape[1],) * 2, device=T.device)
        for i, s in self.parts:
            part = node_sums(T[s], G[:, :, s], self.own, self.use, self.W[i], self.V[i], self.weight[i], log_w[s])
            ll, score, mean2 = ll + part[0], score + part[3], mean2 + part[4]
            counts, second = counts.index_add(0, s, part[1]), second.index_add(0, s, part[2])
        return ll, score, self.core.louis(F, counts, B, second, mean2, self.row, self.use, self.n_rows)

    def _bend(self, x: torch.Tensor, score: torch.Tensor, prior: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """The loss with the score of the numbers held, whose Hessian the chain rule adds; and the numbers that move."""
        n, log_prior = self.numbers(x)
        n = n.reshape(-1)[self.use]
        return -(score * n).sum() - (log_prior if prior else 0.0 * log_prior), n

    def loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """-log p(y, x) and its Hessian in x = (u, h). A pure function: `torch.func` differentiates it further."""
        ll, score, H_n = self._units(x)
        J = torch.func.jacfwd(lambda x: self._bend(x, score)[1])(x)
        bend = lambda x: self._bend(x, score)[0]
        return -ll - self.numbers(x)[1], J.T @ H_n @ J + torch.func.jacfwd(torch.func.jacrev(bend))(x)

    def profile_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """The gradient in h of -log p(h | y), u integrated by Laplace: L + log|H_uu| / 2 along the modes u(h) of L, at x = (u(h), h)."""
        q = self.eng.q_u

        def laplace(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            L, H = self.loss(x)
            return L + 0.5 * torch.linalg.slogdet(H[:q, :q])[1], H

        g, H = torch.func.grad(laplace, has_aux=True)(x)
        return g[q:] - H[q:, :q] @ torch.linalg.solve(H[:q, :q], g[:q])  # du / dh = -H_uu^-1 H_uh

    @compiled_kernels(False)
    def curvature(self, x: np.ndarray, prior: bool = True) -> np.ndarray:
        """Exact Hessian of -log p(y | u, h) in x = (u, h), minus that of the log prior unless `prior` is False."""
        key = (x.tobytes(), self.nodes.spacing, prior)
        if self.last is None or self.last[0] != key:
            with torch.no_grad():
                x_t = torch.tensor(x, dtype=torch.float64, device=self.eng.device)
                self._place(x_t)
                _, score, H_n = self._units(x_t)
            with torch.enable_grad():  # nothing differentiates this any further, so plain autograd does the chain rule: it is faster
                x_t.requires_grad_()
                bend, n = self._bend(x_t, score, prior)
                g = torch.autograd.grad(bend, x_t, create_graph=True)[0]
                J, B = (grad_rows(v, x_t, torch.eye(len(v), device=x_t.device), len(v)) for v in (n, g))
            H = J.T @ H_n @ J + B
            self.last = (key, (0.5 * (H + H.T)).cpu().numpy())
        return self.last[1]

    @compiled_kernels(False)
    def profile(self, x: np.ndarray, hessian: bool = False) -> np.ndarray:
        """`profile_gradient()` at the mode x = (u(h), h), or the Hessian in h: its derivative along the modes."""
        q, x_t = self.eng.q_u, torch.tensor(x, dtype=torch.float64, device=self.eng.device)
        with torch.no_grad():
            self._place(x_t)
            if not hessian:
                return self.profile_gradient(x_t).cpu().numpy()
            H = torch.as_tensor(self.curvature(x), device=x_t.device)
            ways = torch.cat([-torch.linalg.solve(H[:q, :q], H[:q, q:]), torch.eye(len(x) - q, device=x_t.device)])
            out = torch.func.vmap(lambda w: torch.func.jvp(self.profile_gradient, (x_t,), (w,))[1])(ways.T)
        return (0.5 * (out + out.T)).cpu().numpy()
