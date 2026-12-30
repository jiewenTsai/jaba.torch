"""The marginal likelihood as one pure function of tensors: value, gradient and exact curvature.

It knows a family of responses, not a model. A row (an item, or an item in a group) has numbers: slopes c, an intercept o and the
other arguments x of the family, such as cut points. The predictor at node z is c'z + o. A cell is a row with one value of y. A model
says how its parameters make the rows, and the chain rule does the rest (`rows.py`).

The units enter through W [N, M] only: how often unit i has cell m. The score of a unit at a node is linear in its row of W, so the
units can be added up first, into one small matrix for each node (`node_sums()`), and no score of a single unit is ever stored.

Nothing here is derived by hand. The log-likelihood is the one of `ops.py`; its derivatives in the predictor and in x come from
`torch.func`, inside the function. So the whole can be compiled, or exported to a file that runs without Python (`export_core()`).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.fx.experimental.proxy_tensor

from .ops import OUTCOME_REGISTRY


class Core(torch.nn.Module):
    """`extra`: (name, width) of the other arguments of the family; width 0 is one number, without an axis."""

    def __init__(self, dist: str, link: str, extra: Tuple[Tuple[str, int], ...] = ()):
        super().__init__()
        self.dist, self.link, self.extra = dist, link, tuple(extra)

    def loglik(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """log p(y | v) for each element; v [..., 1 + E] is the predictor and then x."""
        x, at = {}, 1
        for name, width in self.extra:
            x[name] = v[..., at : at + width] if width else v[..., at]
            at += max(1, width)
        eta = v[..., 0]
        return OUTCOME_REGISTRY[self.dist](y.expand(eta.shape), eta, torch.ones_like(eta, dtype=torch.bool), self.link, x)

    def cells(self, c, o, x, y, row, z) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """log p of each cell at each node [S, M], and its first [S, M, L] and second [S, M, L, L] derivatives in v."""
        eta = z @ c[row].T + o[row]
        v = torch.cat([eta.unsqueeze(2), x[row].unsqueeze(0).expand(z.shape[0], y.shape[0], x.shape[1])], dim=2)
        total = lambda v: self.loglik(v, y).sum()  # the elements do not meet, so one pass gives the derivatives of all
        first = torch.func.grad(total)
        second = [torch.func.grad(lambda v, k=k: first(v)[..., k].sum())(v) for k in range(v.shape[2])]
        return self.loglik(v, y), first(v), torch.stack(second, dim=3)

    def table(self, c, o, x, y, row, z) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What all units share: log p of each cell [S, M], its slopes [P, M, S] and curvature [M, S, P, P] in (c, o, x) of its row."""
        T, g, H = self.cells(c, o, x, y, row, z)
        B = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)  # d eta / d (c, o)
        G = torch.cat([g[:, :, :1] * B.unsqueeze(1), g[:, :, 1:]], dim=2)
        top = H[:, :, :1, :1] * B[:, None, :, None] * B[:, None, None, :]
        side = H[:, :, :1, 1:] * B[:, None, :, None]
        F = torch.cat([torch.cat([top, side], dim=3), torch.cat([side.transpose(2, 3), H[:, :, 1:, 1:]], dim=3)], dim=2)
        return T, G.permute(2, 1, 0).contiguous(), F.transpose(0, 1).contiguous()

    def contracted_curvature(self, F, row, use, n_rows, Q) -> torch.Tensor:
        """k [M, S] with <k, counts> = <Q, `curvature()`>."""
        P = F.shape[2]
        p, i = use // n_rows, use % n_rows
        full = torch.zeros((n_rows, P, P), dtype=F.dtype, device=F.device)
        block = full.index_put((i.unsqueeze(1), p.unsqueeze(1), p), Q * (i.unsqueeze(1) == i), accumulate=True)
        return -(F * block[row].unsqueeze(1)).sum(dim=(2, 3))

    def louis(self, F, counts, A, second, mean2, row, use, n_rows) -> torch.Tensor:
        """The Hessian [U, U] of -log-likelihood in the numbers: E[complete-data curvature] - Cov(score) (Louis' identity)."""
        P = F.shape[2]
        block = torch.zeros((n_rows, P, P), dtype=F.dtype, device=F.device).index_add(0, row, (counts.T[:, :, None, None] * F).sum(dim=1))
        p, i = use // n_rows, use % n_rows
        curv = -block[i.unsqueeze(1), p.unsqueeze(1), p] * (i.unsqueeze(1) == i)
        S, U = A.shape[0], A.shape[1]
        square = (A @ second).transpose(0, 1).reshape(U, S * A.shape[2]) @ A.transpose(0, 1).reshape(U, S * A.shape[2]).T
        return curv - (square - mean2)

    def forward(self, c, o, x, y, row, W, weight, use, z, log_w) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-log-likelihood, its gradient [U] and Hessian [U, U] in the numbers `use` of the rows, p * n_rows + row for number p.

        c [I, d], o [I], x [I, E] are the rows; y [M], row [M] the cells; W [N, M] the counts, of weight [N] units each; z [S, d],
        log_w [S] the nodes.
        """
        T, G, F = self.table(c, o, x, y, row, z)
        A = slopes(G, row, use, c.shape[0])
        own = torch.zeros((y.shape[0], c.shape[0]), dtype=c.dtype, device=c.device).index_put((torch.arange(y.shape[0]), row), torch.ones_like(log_w[:1]))
        ll, counts, second, score, mean2 = node_sums(T, G, own, use, W, W, weight, log_w)
        return -ll, -score, self.louis(F, counts, A, second, mean2, row, use, c.shape[0])


def slopes(G, row, use, n_rows) -> torch.Tensor:
    """A [S, U, M]: the derivative of the log-likelihood of cell m at node s in each number that moves."""
    return (G[use // n_rows] * (row == (use % n_rows).unsqueeze(1)).unsqueeze(2)).permute(2, 0, 1)


def node_sums(T, G, own, use, W, V, weight, log_w) -> Tuple[torch.Tensor, ...]:
    """Sums over the units: log-likelihood; expected counts [S, M]; the second moments [S, R, R] of the rows of V at each node; the
    expected score [U]; and the sum of the squares of the mean score of a unit [U, U].

    The score of unit i at node s is A[s] W[i]' (`slopes()`). With W = V E, the sum of E[score score'] over the units is then that of
    A[s] E' second[s] E A[s]' over the nodes. `own` [M, I] is 1 where a cell belongs to a row.
    """
    N, S, R = W.shape[0], T.shape[0], V.shape[1]
    joint = W @ T.T + log_w
    ll = torch.logsumexp(joint, dim=1)
    r = torch.exp(joint - ll.unsqueeze(1))
    n = (r * weight.unsqueeze(1)).T
    second = ((n.unsqueeze(1) * V.T).reshape(S * R, N) @ V).reshape(S, R, R)
    mean = torch.cat([((r @ g.T) * W) @ own for g in G.unbind(0)], dim=1)[:, use]
    return ll @ weight, n @ W, second, mean.T @ weight, (mean.T * weight) @ mean


def export_core(core: Core, example: List[torch.Tensor], path: str) -> str:
    """Compile the core ahead of time into the file `path` (.pt2). Units, rows, cells and nodes can have any number.

    The file reads the memory of its inputs as rows after rows: give it contiguous tensors, or the numbers are wrong without an error.
    """
    N, I, M, S, U = (torch.export.Dim(k, min=2) for k in ("units", "rows", "cells", "nodes", "numbers"))
    shapes = ({0: I}, {0: I}, {0: I}, {0: M}, {0: M}, {0: N, 1: M}, {0: N}, {0: U}, {0: S}, {0: S})
    # First write the derivatives out as ordinary operations: the exporter does not follow `torch.func` itself
    plain = torch.fx.experimental.proxy_tensor.make_fx(core, tracing_mode="symbolic")(*example)
    with torch.no_grad():
        program = torch.export.export(plain, tuple(example), dynamic_shapes=shapes)
    return torch._inductor.aoti_compile_and_package(program, package_path=path)
