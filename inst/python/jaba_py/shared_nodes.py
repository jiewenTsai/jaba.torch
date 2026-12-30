"""One set of nodes for all units: the sum over theta written as a table and a count matrix.

A rewrite of the graph. Two responses with the same y, item, group, ... have the same log-likelihood at every node, so it is
computed once, in a cell of a table. A unit adds up its cells:

    log p(y_i, node s) = log w_s + sum_m W[i, m] T[s, m]        W[i, m]: how often unit i has cell m

The gradient needs no derivative through this sum (Fisher's identity): with r[i, s] = p(node s | y_i), it is the gradient of
sum_{s, m} (r' W)[s, m] T[s, m], where r' W are the expected counts of the E step of EM.

Expressions and index columns decide whether the rewrite applies: no unit may have its own values besides its responses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .ast_eval import ast_children, ast_names

REACH = 6.0  # the grid ends at 6 prior sds
POSTERIOR_REACH = 4.4  # `n_points` nodes per dimension lie within 4.4 posterior sds of a unit
MIXES = ("mean", "colSums", "t", "c")  # these functions mix the responses, or move them to another place
CHUNK = 1 << 18  # units x nodes at a time: this fits in the cache


def cell_columns(asts: List[Any], env: Dict[str, torch.Tensor], columns: set, latents: set, plate: Optional[str]) -> Optional[set]:
    """The columns of the responses that the expressions read, or None when a response reads something else of its own."""
    read: set = set()

    def one_slice(node: Any) -> bool:
        """`sum(a[item, 1:D])` adds up one slice for each response, not the responses."""
        if isinstance(node, dict) and node["kind"] == "index" and any(ix["kind"] == "slice_all" for ix in node["idx"]):
            return any(ast_names(ix) & columns for ix in node["idx"])
        return any(one_slice(c) for c in ast_children(node))

    def walk(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        if node["kind"] == "native":
            return False
        if node["kind"] == "var":
            name = str(node["name"])
            if name in columns:
                read.add(name)
                return name != plate
            return name in latents or name not in env or env[name].ndim == 0
        if node["kind"] == "index" and node["target"]["kind"] == "var":
            idx = node["idx"]
            if str(node["target"]["name"]) in latents:
                return all(ix == {"kind": "var", "name": plate} or walk(ix) for ix in idx)
            if str(node["target"]["name"]) not in columns:
                return all(walk(ix) for ix in idx)
        fn = node.get("fn")
        if fn in MIXES or (fn in ("sum", "prod") and not one_slice(node["args"][0])):
            return False
        return all(walk(c) for c in ast_children(node))

    return read if all(walk(a) for a in asts) else None


class SharedNodes:
    """The cells of a model, and the grid of the continuous latent variables."""

    def __init__(self, eng: Any, cells: np.ndarray, packs: Dict[str, Dict[str, Any]], n_cells: int):
        self.eng = eng
        self.cells = torch.as_tensor(cells, device=eng.device)  # [N, K]: the cell of each term of `_unit_elements()`, or -1
        self.packs, self.n_cells = packs, n_cells
        i, k = np.nonzero(cells >= 0)
        self._at, self._full = (i, cells[i, k]), 20 * len(i) >= eng.n_units * n_cells
        self.spacing = np.inf
        self.rows: Any = False  # the rows of `rows.py`; False until they are asked for
        self._place(np.inf)

    @staticmethod
    def build(eng: Any) -> Optional["SharedNodes"]:
        """None when the rewrite does not apply."""
        if eng.d_theta == 0 and eng.C_classes == 1:
            return None
        N = eng.n_units
        long = {k for k, v in eng.raw_tensors.items() if v.ndim > 0 and v.shape[0] == N}
        long |= {str(blk["var"]) for blk, _, _, shp in [*eng.u_slices, *eng.h_slices] if shp[0] == N}
        asts = [sc.get(k) for sc in eng.l1_cont for k in ("mean_ast", "sd_ast", "cov_ast", "corr_ast")] + [d["prob_ast"] for d in eng.l1_disc]
        if any(a is not None and ast_names(a) & long for a in asts):
            return None

        latents = {str(s["var"]) for s in [*eng.l1_cont, *eng.l1_disc]}
        vectors = {str(blk["var"]): torch.empty(shp) for blk, _, _, shp in [*eng.u_slices, *eng.h_slices] if int(np.prod(shp)) > 1}
        blocks, packs, reads, start = [], {}, {}, 0
        if eng.l1_disc:  # the class probability is a cell that every unit has once
            blocks.append(np.where(eng.has_obs_unit.cpu().numpy(), 0, -1)[:, None])
            start = 1
        for ov in eng.outcomes:
            pk, y = eng.outcome_packs[ov["name"]], str(ov["name"])
            columns = {k for k, v in pk["env"].items() if v.ndim >= 3 and v.shape[0] == N}
            read = cell_columns(
                [ov["eta_ast"], *(ov.get("extra_asts") or {}).values()], {**pk["env"], **vectors}, columns, latents, pk["plate"]
            )
            if read is None or y not in columns:
                return None
            mask = pk["mask"][:, 0].cpu().numpy()
            i, k = np.nonzero(mask)
            values = [pk["env"][c][:, 0].cpu().numpy()[i, k].reshape(len(i), -1).astype(np.float64) for c in sorted(read | {y})]
            _, first, cell = np.unique(np.hstack(values), axis=0, return_index=True, return_inverse=True)
            block = np.full(mask.shape, -1)
            block[i, k] = start + cell.reshape(-1)
            blocks.append(block)
            start += len(first)
            env = dict(pk["env"])
            at = (torch.as_tensor(i[first], device=eng.device), torch.as_tensor(k[first], device=eng.device))
            for c in columns:
                env[c] = pk["env"][c][:, 0][at].unsqueeze(0).unsqueeze(0)
            reads[y] = np.hstack([v for c, v in zip(sorted(read | {y}), values) if c != y] + [np.zeros((len(i), 1))])[first]
            packs[y] = {**pk, "env": env, "mask": torch.ones((1, 1, len(first)), dtype=torch.bool, device=eng.device)}
        nodes = SharedNodes(eng, np.hstack(blocks), packs, start)
        nodes.reads = reads  # what each cell reads besides y
        return nodes

    def _place(self, spacing: float) -> None:
        d, dev = self.eng.d_theta, self.eng.device
        self.spacing = spacing
        if d == 0 or not np.isfinite(spacing):
            self.z, self.log_w = torch.zeros((1, 1, d), device=dev), torch.zeros(1, device=dev)
        else:
            m = int(np.ceil(REACH / spacing))
            axis = spacing * torch.arange(-m, m + 1, dtype=torch.float64, device=dev)
            z = torch.cartesian_prod(*[axis] * d).reshape(-1, d)
            z = z[(z ** 2).sum(dim=1) <= (REACH + 1e-9) ** 2]
            log_w = -0.5 * (z ** 2).sum(dim=1)
            self.z, self.log_w = z.unsqueeze(0), log_w - torch.logsumexp(log_w, dim=0)
        n_nodes = len(self.log_w) * self.eng.C_classes
        size, N = max(32, CHUNK // n_nodes), self.eng.n_units
        self.parts = []
        i, m = self._at
        for i0 in range(0, N, size):
            use = (i >= i0) & (i < i0 + size)
            at = torch.as_tensor(np.stack([i[use] - i0, m[use]]), device=dev)
            shape, one = (min(size, N - i0), self.n_cells), torch.ones(at.shape[1], device=dev)
            if self._full:
                W = torch.zeros(shape, device=dev).index_put_((at[0], at[1]), one, accumulate=True)
            else:
                W = torch.sparse_coo_tensor(at, one, shape, check_invariants=False).coalesce()
            self.parts.append((torch.arange(i0, min(N, i0 + size), device=dev), W))

    @property
    def n_nodes(self) -> int:
        return self.eng.C_classes * len(self.log_w)

    def cheaper(self, spacing: float) -> bool:
        """Fewer terms than with nodes of its own for each unit?"""
        d = self.eng.d_theta
        ball = {0: 1.0, 1: 2.0, 2: np.pi, 3: 4.0 * np.pi / 3.0}[d] * (REACH / spacing) ** d if d else 1.0
        return ball * (self.n_cells + self.eng.n_units) < self.eng.n_units * self.cells.shape[1] * self.eng.n_points ** d

    def table(self, env: Dict[str, torch.Tensor], grids: List[Tuple[torch.Tensor, Dict[str, Any]]]) -> torch.Tensor:
        """T [S, M]: every cell at every node, the classes one after another."""
        return torch.cat([torch.cat(self.eng._unit_elements(z, env, packs=self.packs, **kw), dim=2)[0] for z, kw in grids])

    def posterior(self, T: torch.Tensor, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(log p(y_i), p(node | y_i)) for the units of one part."""
        lj = (torch.sparse.mm(W, T.T) if W.is_sparse else W @ T.T) + self.log_w.repeat(self.eng.C_classes)
        ll = torch.logsumexp(lj, dim=1)
        return ll, torch.exp(lj - ll.unsqueeze(1))

    @torch.no_grad()
    def expected_counts(self, T: torch.Tensor) -> Tuple[float, torch.Tensor]:
        """(sum_i log p(y_i), r' W [S, M])."""
        total, counts = 0.0, torch.zeros_like(T)
        for _, W in self.parts:
            ll, r = self.posterior(T, W)
            total += float(ll.sum())
            counts += (torch.sparse.mm(W.transpose(0, 1), r).T if W.is_sparse else r.T @ W)
        return total, counts
