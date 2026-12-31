"""The layer of theta, integrated out: -log p(y, u, h) as a pure function of x = (u, h) that returns its value and its Hessian.

The layers above need nothing else. All derivatives come from automatic differentiation. `Rows` (`rows.py`) is the fast form for
models whose responses to one item share a table; `Units` below is the form for every other model.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .ops import compiled_kernels
from .sparse_hess import grad_rows, group_seeds, star_coloring

Piece = Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def _along(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, ways: torch.Tensor, size: int, last: bool = False) -> torch.Tensor:
    """The derivatives of f at x along each row of `ways`; `size` numbers in f limit how many go together.

    `last`: nothing differentiates the result again. Then two passes of plain autograd give the same numbers faster.
    """
    if last:
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            out = f(x)
            dummy = torch.zeros_like(out, requires_grad=True)
            return grad_rows(torch.autograd.grad(out, x, dummy, create_graph=True)[0], dummy, ways, size)
    return torch.func.vmap(lambda w: torch.func.jvp(f, (x,), (w,))[1], chunk_size=max(1, 8_000_000 // max(1, size)))(ways)


def _products(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, ways: torch.Tensor, size: int, last: bool = False) -> torch.Tensor:
    """The Hessian of a number f(x) times each row of `ways`."""
    if last:
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            return grad_rows(torch.autograd.grad(f(x), x, create_graph=True)[0], x, ways, size)
    return _along(torch.func.grad(f), x, ways, size)


class Marginal:
    """What both forms share. `pieces(x)`: pure functions x -> (value, Hessian) whose sum is -log p(y, x), with nodes that fit x.

    With `only_u` the Hessian may be that in u alone.
    """

    eng: Any
    kept: Optional[Tuple[Any, np.ndarray]] = None
    last = False  # does nothing differentiate the pieces? See `_along()`
    size = 1  # numbers in the graph of a piece, for the memory

    def pieces(self, x: torch.Tensor, only_u: bool = False) -> List[Piece]:
        raise NotImplementedError

    @compiled_kernels(False)
    def curvature(self, x: np.ndarray) -> np.ndarray:
        """The Hessian in x = (u, h). The last one is kept: the layers above ask for it more than once."""
        shared = self.eng.__dict__.get("_shared")
        key = (x.tobytes(), None if shared is None else shared.spacing)
        if self.kept is None or self.kept[0] != key:
            with torch.no_grad():
                H = self._curvature(torch.tensor(x, dtype=torch.float64, device=self.eng.device))
            self.kept = (key, (0.5 * (H + H.T)).cpu().numpy())
        return self.kept[1]

    def _curvature(self, x: torch.Tensor) -> torch.Tensor:
        self.last = True
        try:
            return sum(f(x)[1] for f in self.pieces(x))
        finally:
            self.last = False

    @compiled_kernels(False)
    def profile(self, x: np.ndarray, hessian: bool = False) -> np.ndarray:
        """The next layer: the gradient in h of -log p(h | y), or its Hessian, at x = (u(h), h) with u(h) the mode.

        u gets a normal distribution (Laplace), so this is L(x) + T(x) along the modes, with T = log|H_uu| / 2. The pieces are added up
        one at a time: the gradient of T is that of <M, H_uu> / 2 with M = H_uu^-1 held.
        """
        q, x_t = self.eng.q_u, torch.tensor(x, dtype=torch.float64, device=self.eng.device)
        H = torch.as_tensor(self.curvature(x), device=x_t.device)
        with torch.no_grad():
            M = torch.linalg.inv(H[:q, :q])
            ways = torch.cat([-M @ H[:q, q:], torch.eye(len(x) - q, device=x_t.device)])  # how x moves with each h along the modes
            pieces = self.pieces(x_t, only_u=True)
            half = lambda f, M: torch.func.grad(lambda x: 0.5 * (M * f(x)[1][:q, :q]).sum())
            value = lambda f: torch.func.grad(lambda x: f(x)[0])
            T = sum(half(f, M)(x_t) for f in pieces)
            if not hessian:
                return (ways.T @ (T + sum(value(f)(x_t) for f in pieces))).cpu().numpy()
            # dT = <dM, H_uu> / 2 + <M, dH_uu> / 2 for each way
            dH = sum(_along(lambda x: f(x)[1][:q, :q], x_t, ways.T, self.size) for f in pieces)
            dT = sum(_along(half(f, M), x_t, ways.T, self.size) + torch.stack([half(f, -M @ d @ M)(x_t) for d in dH]) for f in pieces)
            # The modes bend: u'' solves H_uu u'' + d3L = 0, and T_u' u'' needs d3L in one direction only
            bend = torch.cat([M @ T[:q], x_t.new_zeros(len(x) - q)])[None]
            d3L = sum(_along(lambda x: f(x)[1], x_t, bend, self.size)[0] for f in self.pieces(x_t))
            out = ways.T @ (H - d3L) @ ways + dT @ ways
        return (0.5 * (out + out.T)).cpu().numpy()


class _Pattern:
    """How to get the Hessian in the first n of the P numbers of x from few products: which of them the responses read [n, N, K]."""

    def __init__(self, reads: torch.Tensor, P: int):
        n, device = len(reads), reads.device
        self.n, self.owner = n, []
        for j, mine in enumerate(reads):
            o = next((o for o in self.owner if bool((o[mine] == n).all())), None)
            if o is None:
                o = torch.full(mine.shape, n, dtype=torch.long, device=device)  # n: nobody
                self.owner.append(o)
            o[mine] = j
        flat = reads.reshape(n, -1).to(torch.float32)
        link = ((flat @ flat.T) > 0).cpu().numpy() | np.eye(n, dtype=bool)
        groups, hub = star_coloring(link)
        eye = torch.eye(n + 1, P, device=device)
        eye[n] = 0.0
        self.picks = torch.stack([eye[torch.unique(o)].sum(dim=0) for o in self.owner]) if self.owner else eye[:0]
        self.seeds = torch.nn.functional.pad(torch.as_tensor(group_seeds(n, groups), device=device), (0, P - n))
        # where each entry of the Hessian is among the products [groups, P]; the last place is 0
        at = np.full((n, n), len(groups) * P)
        for c, grp in enumerate(groups):
            for j in grp:
                at[link[j], j] = c * P + np.nonzero(link[j])[0]
        at[hub] = at[:, hub].T
        self.at = torch.as_tensor(at, device=device)


class Units(Marginal):
    """Every model. The Hessian is E[complete-data Hessian] - sum_i Cov(score_i) over the posterior of theta (Louis' identity).

    Numbers of x that no response shares are differentiated together (`owner`), and columns of the complete-data Hessian that do not
    meet come from one product (`star_coloring()`). Both are read from the expressions and the index columns (`_Pattern`).
    """

    def __init__(self, eng: Any, held: Optional[List[Tuple[torch.Tensor, torch.Tensor, Any]]] = None):
        """`held`: nodes z [B, S, d] and log weights [B, S] for the units idx, in place of those of the quadrature."""
        self.eng, self.P, self.held = eng, eng.q_u + eng.dim_h, held
        self.direct = eng.d_theta == 0 and eng.C_classes == 1  # nothing to integrate
        reads = eng._response_reads(by_unit=self.direct, with_h=True)  # [P, N, K]
        table = None if self.direct or held is not None else eng._shared
        if table is not None:  # what each cell reads
            i, k = torch.nonzero(table.cells >= 0, as_tuple=True)
            cells = torch.zeros((self.P, table.n_cells), dtype=torch.bool, device=eng.device)
            cells[:, table.cells[i, k].to(torch.long)] = reads[:, i, k]
            reads = cells.unsqueeze(1)
            self.W = torch.zeros((eng.n_units, table.n_cells), device=eng.device).index_put((i, table.cells[i, k].to(torch.long)), torch.ones(len(i), device=eng.device), accumulate=True)
        self.all = _Pattern(reads, self.P)
        self.only_u = _Pattern(reads[: eng.q_u], self.P) if eng.q_u > 0 else None
        self.z: Any = None
        nodes = eng.sampled or eng.n_points ** eng.d_theta
        self.size = 5 * (nodes * table.n_cells if table is not None else min(1_500_000, eng.n_units * nodes * eng._max_r_ov))

    def _env(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.eng._unpack_env(x[: self.eng.q_u], x[self.eng.q_u :])[0]

    def pieces(self, x: torch.Tensor, only_u: bool = False) -> List[Piece]:
        eng, env, form = self.eng, self._env(x), self.only_u if only_u else self.all
        if self.direct:
            loglik = lambda x: eng._eval_unit_mll_vector(x[: eng.q_u], x[eng.q_u :], {})
            one = torch.ones(eng.n_units, device=eng.device)
            return [lambda x: self.prior(x, form.n), lambda x: (-loglik(x).sum(), self._hessian(loglik, one, x, form))]
        if self.held is not None:
            return [lambda x: self.prior(x, form.n), *(self._own([(z, {})], log_w, idx, form) for z, log_w, idx in self.held)]
        table = eng._shared_nodes(env)
        if table is not None:
            grids = [(table.z, kw) for kw in eng._classes()]
            parts = [self._shared(grids, table.log_w.repeat(eng.C_classes), self.W[i], form) for i, _ in table.parts]
        else:
            parts, modes = [], []
            for idx in eng._unit_chunks():
                with torch.enable_grad():  # the modes of the units come from derivatives in theta
                    grids, log_w, z = eng._own_nodes(env, self.z, 6 if self.z is None else 4, idx)
                parts.append(self._own(grids, log_w, idx, form))
                modes.append(z)
            if eng.d_theta > 0:
                self.z = [torch.cat(m) for m in zip(*modes)] if eng.l1_disc else torch.cat(modes)
        return [lambda x: self.prior(x, form.n), *parts]

    def prior(self, x: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        f = lambda x: -sum(self.eng._unpack_env(x[: self.eng.q_u], x[self.eng.q_u :])[1:])
        return f(x), _products(f, x, torch.eye(n, self.P, device=x.device), self.P, self.last)[:, :n]

    def _hessian(self, terms: Callable[[torch.Tensor], torch.Tensor], w: torch.Tensor, x: torch.Tensor, form: _Pattern) -> torch.Tensor:
        """The Hessian of -sum(w * terms(x)) with w held."""
        products = _products(lambda x: -(w * terms(x)).sum(), x, form.seeds, w.numel(), self.last)
        return torch.cat([products.reshape(-1), x.new_zeros(1)])[form.at]

    def _own(self, grids: Any, log_w: torch.Tensor, idx: Any, form: _Pattern) -> Piece:
        """Units with nodes of their own."""
        eng, P = self.eng, form.n
        seen = (eng.has_obs_unit if idx is None else eng.has_obs_unit[idx]).to(torch.float64).unsqueeze(1)
        log_w = log_w + torch.cat([-0.5 * (z ** 2).sum(dim=2) - 0.5 * eng.d_theta * np.log(2.0 * np.pi) for z, _ in grids], dim=1)
        B = len(seen)
        terms = lambda x: (lambda env: torch.cat([torch.cat(eng._unit_elements(z, env, unit_idx=idx, **kw), dim=2) for z, kw in grids], dim=1))(self._env(x))
        rows = torch.arange(B, device=eng.device).unsqueeze(1)
        at = [((o if idx is None else o[idx]) * B + rows).reshape(-1) for o in form.owner]

        def piece(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            el = terms(x)  # [B, S, K]
            joint = el.sum(dim=2) + log_w
            r = torch.softmax(joint, dim=1) * seen
            score = el.new_zeros(((P + 1) * B, el.shape[1]))  # [P, B, S]
            for d, i in zip(_along(terms, x, form.picks, el.numel(), self.last), at):
                d = d.transpose(1, 2).reshape(-1, el.shape[1])
                score = score.index_add(0, i, d)
            score = score[: P * B].reshape(P, B, -1)
            mean = (score * r).sum(dim=2)
            cov = (score * r).reshape(P, -1) @ score.reshape(P, -1).T - mean @ mean.T
            return -(torch.logsumexp(joint, dim=1) * seen[:, 0]).sum(), self._hessian(terms, r.unsqueeze(2), x, form) - cov

        return piece

    def _shared(self, grids: Any, log_w: torch.Tensor, W: torch.Tensor, form: _Pattern) -> Piece:
        """Units that read the same table of cells [S, M] at the same nodes."""
        eng, P = self.eng, form.n
        table = lambda x: eng._shared.table(self._env(x), grids)
        own = [torch.nn.functional.one_hot(o[0], P + 1)[:, :P].to(torch.float64) for o in form.owner]
        seen = (W.sum(dim=1) > 0).to(torch.float64)

        def piece(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            T = table(x)
            joint = W @ T.T + log_w
            r = torch.softmax(joint, dim=1) * seen.unsqueeze(1)
            second = torch.einsum("is,im,in->smn", r, W, W)
            A, mean = T.new_zeros((len(T), P, T.shape[1])), T.new_zeros((len(W), P))
            for d, o in zip(_along(table, x, form.picks, T.numel(), self.last), own):
                A, mean = A + d.unsqueeze(1) * o.T, mean + ((r @ d) * W) @ o
            cov = ((A @ second).transpose(0, 1).reshape(P, -1)) @ A.transpose(0, 1).reshape(P, -1).T - mean.T @ mean
            return -(torch.logsumexp(joint, dim=1) * seen).sum(), self._hessian(table, r.T @ W, x, form) - cov

        return piece
