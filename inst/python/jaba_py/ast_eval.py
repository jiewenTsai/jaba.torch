"""Generic PyTorch float64 JSON-AST evaluator with strict 1-based->0-based index bounds checks."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_SQRT2 = math.sqrt(2.0)


def _as_tensor(val: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val
    return torch.tensor(val, dtype=torch.float64, device=device)


def _align_binary(
    a: torch.Tensor,
    b: torch.Tensor,
    context: str = "obs",
    n_units: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align 3D [B, Q, R] with 4D [B, Q, R, K], 1D [K] with 3D [B, Q, R] in obs, and [N] with [C] in unit."""
    if a.ndim == 4 and b.ndim == 3:
        return a, b.unsqueeze(-1)
    if a.ndim == 3 and b.ndim == 4:
        return a.unsqueeze(-1), b
    if context == "obs":
        if a.ndim == 1 and b.ndim == 3 and a.shape[0] > 1:
            return a.view(1, 1, 1, -1), b.unsqueeze(-1)
        if b.ndim == 1 and a.ndim == 3 and b.shape[0] > 1:
            return a.unsqueeze(-1), b.view(1, 1, 1, -1)
    elif context == "unit":
        if a.ndim == 1 and b.ndim == 1 and a.shape[0] != b.shape[0] and a.shape[0] > 1 and b.shape[0] > 1:
            if n_units is not None and a.shape[0] == n_units:
                return a.unsqueeze(1), b.unsqueeze(0)
            if n_units is not None and b.shape[0] == n_units:
                return a.unsqueeze(0), b.unsqueeze(1)
    return a, b


def _to_0based_index(idx_val: Any, dim_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Convert 1-based R indices to 0-based PyTorch long indices with strict bounds validation."""
    t = _as_tensor(idx_val, device=device)
    if t.dtype in (torch.int32, torch.int64, torch.int16, torch.int8):
        idx = (t - 1).to(torch.long)
    else:
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError("eval_ast: index expression produced non-finite values (NA/NaN/Inf)")
        if not bool(torch.equal(t, torch.round(t))):
            raise ValueError("eval_ast: index expression produced non-integer values")
        idx = (t.long() - 1)
    if idx.numel() > 0:
        mn = int(idx.min().item())
        mx = int(idx.max().item())
        if mn < 0 or mx >= dim_size:
            raise IndexError(
                f"eval_ast: 1-based index out of range [{mn + 1}, {mx + 1}] for axis of size {dim_size}"
            )
    return idx


def eval_ast(
    node: Dict[str, Any],
    env: Dict[str, torch.Tensor],
    context: str = "obs",
    plate_var: Optional[str] = None,
    l1_tensors: Optional[Dict[str, torch.Tensor]] = None,
    n_units: Optional[int] = None,
    r_max: int = 1,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Recursively evaluate a serialized R AST node into a PyTorch Tensor."""
    kind = node["kind"]
    if kind == "const":
        return torch.tensor(float(node["val"]), dtype=torch.float64, device=device)
    if kind == "const_vec":
        return torch.tensor(node["val"], dtype=torch.float64, device=device)
    if kind == "var":
        nm = node["name"]
        if nm in env:
            return env[nm]
        if l1_tensors is not None and nm in l1_tensors:
            return l1_tensors[nm]
        raise KeyError(f"eval_ast: unknown symbol '{nm}' (available: {sorted(env.keys())})")

    if kind == "index":
        target_node = node["target"]
        idx_nodes = node["idx"]
        # Fast path: Layer 1 latent indexed by primary/outcome plate: theta[person], eta[person, k], alpha[person, ]
        if (
            l1_tensors is not None
            and target_node["kind"] == "var"
            and target_node["name"] in l1_tensors
            and idx_nodes[0]["kind"] == "var"
        ):
            base_l1 = l1_tensors[target_node["name"]]
            if len(idx_nodes) == 1:
                return base_l1
            # Second axis is slice_all (e.g. alpha[person, ] -> [B, Q, 1, K])
            if idx_nodes[1]["kind"] == "slice_all":
                return base_l1.unsqueeze(2) if base_l1.ndim == 3 else base_l1
            # Multi-column Layer 1: base_l1 has shape [B, Q, C_k] -> select column axis 2
            col_ix = eval_ast(
                idx_nodes[1], env, context=context, plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            col_0 = _to_0based_index(col_ix, base_l1.shape[2], device=device)
            if col_0.ndim == 0:
                return base_l1[:, :, col_0].unsqueeze(-1)
            if col_0.ndim == 3:
                col_exp = col_0.expand(base_l1.shape[0], base_l1.shape[1], col_0.shape[-1])
                return torch.gather(base_l1, 2, col_exp)
            return base_l1[:, :, col_0]

        target_t = eval_ast(
            target_node, env, context="param", plate_var=plate_var,
            l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
        )
        # Guard 0D scalar accidentally indexed with [1] (e.g. J == 1)
        if target_t.ndim == 0 and len(idx_nodes) == 1:
            iv = eval_ast(
                idx_nodes[0], env, context=context, plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            idx0 = _to_0based_index(iv, 1, device=device)
            return target_t.expand(idx0.shape)

        py_idx = []
        for axis, ixn in enumerate(idx_nodes):
            if ixn["kind"] == "slice_all":
                py_idx.append(slice(None))
            else:
                iv = eval_ast(
                    ixn, env, context=context, plate_var=plate_var,
                    l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
                )
                if axis >= target_t.ndim:
                    raise IndexError(f"eval_ast: too many indices ({len(idx_nodes)}) for {target_t.ndim}D tensor")
                py_idx.append(_to_0based_index(iv, target_t.shape[axis], device=device))

        if len(py_idx) == 1:
            return target_t[py_idx[0]]
        return target_t[tuple(py_idx)]

    if kind == "call":
        fn = node["fn"]
        args = node["args"]
        if fn == "%*%":
            lhs_try = eval_ast(
                args[0], env, context=context, plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            rhs = eval_ast(
                args[1], env, context="param", plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            res = torch.matmul(lhs_try, rhs)
            if context == "obs" and res.ndim == 1 and n_units is not None and res.shape[0] == n_units and r_max == 1:
                return res.view(n_units, 1, 1)
            return res

        ev_args = [
            eval_ast(
                a, env, context=context, plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            for a in args
        ]
        if fn == "+":
            a0, a1 = _align_binary(ev_args[0], ev_args[1], context=context, n_units=n_units)
            return a0 + a1
        if fn == "-":
            a0, a1 = _align_binary(ev_args[0], ev_args[1], context=context, n_units=n_units)
            return a0 - a1
        if fn == "neg":
            return -ev_args[0]
        if fn == "*":
            a0, a1 = _align_binary(ev_args[0], ev_args[1], context=context, n_units=n_units)
            return a0 * a1
        if fn == "/":
            a0, a1 = _align_binary(ev_args[0], ev_args[1], context=context, n_units=n_units)
            return a0 / a1
        if fn in ("^", "pow"):
            a0, a1 = _align_binary(ev_args[0], ev_args[1], context=context, n_units=n_units)
            return torch.pow(a0, a1)
        if fn == "exp":
            return torch.exp(ev_args[0])
        if fn == "log":
            return torch.log(ev_args[0])
        if fn == "sqrt":
            return torch.sqrt(ev_args[0])
        if fn == "abs":
            return torch.abs(ev_args[0])
        if fn in ("plogis", "ilogit", "expit"):
            return torch.sigmoid(ev_args[0])
        if fn in ("qlogis", "logit"):
            p = torch.clamp(ev_args[0], 1e-12, 1.0 - 1e-12)
            return torch.log(p) - torch.log1p(-p)
        if fn in ("pnorm", "phi", "iprobit"):
            return 0.5 * (1.0 + torch.erf(ev_args[0] / _SQRT2))
        if fn == "probit":
            p = torch.clamp(ev_args[0], 1e-12, 1.0 - 1e-12)
            return _SQRT2 * torch.erfinv(2.0 * p - 1.0)
        if fn == "cloglog":
            p = torch.clamp(ev_args[0], 1e-12, 1.0 - 1e-12)
            return torch.log(-torch.log1p(-p))
        if fn == "icloglog":
            return -torch.expm1(-torch.exp(torch.clamp(ev_args[0], -30.0, 30.0)))
        if fn == "softplus":
            return F.softplus(ev_args[0])
        if fn == "log1p":
            return torch.log1p(ev_args[0])
        if fn == "expm1":
            return torch.expm1(ev_args[0])
        if fn == "sin":
            return torch.sin(ev_args[0])
        if fn == "cos":
            return torch.cos(ev_args[0])
        if fn == "tanh":
            return torch.tanh(ev_args[0])
        if fn == "atanh":
            return torch.atanh(torch.clamp(ev_args[0], -1.0 + 1e-12, 1.0 - 1e-12))
        if fn == "lgamma":
            return torch.lgamma(ev_args[0])
        if fn == "gamma":
            return torch.exp(torch.lgamma(ev_args[0]))
        if fn == "mean":
            return torch.mean(ev_args[0])
        if fn == "sum":
            return torch.sum(ev_args[0], dim=-1) if (context == "obs" and ev_args[0].ndim >= 4) else torch.sum(ev_args[0])
        if fn == "prod":
            # In obs context with 4D [B, Q, R, K] (e.g. prod(alpha[person, ]^Q[item, ])), reduce over K!
            return torch.prod(ev_args[0], dim=-1) if (context == "obs" and ev_args[0].ndim >= 4) else torch.prod(ev_args[0])
        if fn == ":":
            lo = int(round(float(ev_args[0].item())))
            hi = int(round(float(ev_args[1].item())))
            step = 1 if hi >= lo else -1
            return torch.arange(lo, hi + step, step, dtype=torch.long, device=device)
        if fn == "c":
            parts = [_as_tensor(x, device=device).reshape(-1) for x in ev_args]
            return torch.cat(parts, dim=0)
        raise ValueError(f"eval_ast: unsupported function '{fn}'")

    raise ValueError(f"eval_ast: unknown AST node kind '{kind}'")
