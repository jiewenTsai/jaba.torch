"""
Generic PyTorch float64 JSON-AST evaluator with strict 1-based->0-based bounds checks
and OP_REGISTRY / @register_op extensibility.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_SQRT2 = math.sqrt(2.0)

OP_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}
_CONST_TENSOR_CACHE: Dict[Tuple[float, Optional[torch.device]], torch.Tensor] = {}


def register_op(*names: str):
    """Register a custom AST function operator: fn(*ev_args) -> Tensor."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            OP_REGISTRY[nm] = fn
        return fn
    return _dec


@register_op("exp")
def _op_exp(x): return torch.exp(x)

@register_op("log")
def _op_log(x): return torch.log(x)

@register_op("sqrt")
def _op_sqrt(x): return torch.sqrt(x)

@register_op("abs")
def _op_abs(x): return torch.abs(x)

@register_op("plogis", "ilogit", "expit", "inv_logit")
def _op_plogis(x): return torch.sigmoid(x)

@register_op("qlogis", "logit")
def _op_qlogis(x):
    p = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.log(p) - torch.log1p(-p)

@register_op("pnorm", "phi", "iprobit")
def _op_pnorm(x): return 0.5 * (1.0 + torch.erf(x / _SQRT2))

@register_op("probit")
def _op_probit(x):
    p = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return _SQRT2 * torch.erfinv(2.0 * p - 1.0)

@register_op("cloglog")
def _op_cloglog(x):
    p = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.log(-torch.log1p(-p))

@register_op("icloglog")
def _op_icloglog(x): return -torch.expm1(-torch.exp(torch.clamp(x, -30.0, 30.0)))

@register_op("softplus")
def _op_softplus(x): return F.softplus(x)

@register_op("log1p")
def _op_log1p(x): return torch.log1p(x)

@register_op("expm1")
def _op_expm1(x): return torch.expm1(x)

@register_op("sin")
def _op_sin(x): return torch.sin(x)

@register_op("cos")
def _op_cos(x): return torch.cos(x)

@register_op("tan")
def _op_tan(x): return torch.tan(x)

@register_op("asin")
def _op_asin(x): return torch.asin(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("acos")
def _op_acos(x): return torch.acos(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("atan")
def _op_atan(x): return torch.atan(x)

@register_op("sinh")
def _op_sinh(x): return torch.sinh(x)

@register_op("cosh")
def _op_cosh(x): return torch.cosh(x)

@register_op("log_cosh")
def _op_log_cosh(x):
    ax = torch.abs(x)
    return ax + F.softplus(-2.0 * ax) - math.log(2.0)

@register_op("asinh")
def _op_asinh(x): return torch.asinh(x)

@register_op("acosh")
def _op_acosh(x): return torch.acosh(torch.clamp(x, min=1.0 + 1e-12))

@register_op("tanh")
def _op_tanh(x): return torch.tanh(x)

@register_op("atanh")
def _op_atanh(x): return torch.atanh(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("lgamma")
def _op_lgamma(x): return torch.lgamma(x)

@register_op("gamma")
def _op_gamma(x): return torch.exp(torch.lgamma(x))

@register_op("mean")
def _op_mean(x): return torch.mean(x)

@register_op("c")
def _op_c(*args): return torch.stack([a.reshape(()) for a in args], dim=0)

@register_op("cbind")
def _op_cbind(*args):
    cols = [a.unsqueeze(-1) if a.ndim == 1 else a for a in args]
    return torch.cat(cols, dim=-1)

@register_op("rowSums")
def _op_row_sums(x): return torch.sum(x, dim=-1)

@register_op("colSums")
def _op_col_sums(x): return torch.sum(x, dim=0)

@register_op("t")
def _op_t(x): return x.transpose(-1, -2) if x.ndim >= 2 else x


@register_op("inprod")
def _op_inprod(a, b):
    return (a * b).sum(dim=-1)


@register_op("softplus")
def _op_softplus(x):
    return F.softplus(x)


def _nn_align_hidden(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
):
    w1_b, b1_b, w2_b = torch.broadcast_tensors(w1, b1, w2)
    if w1_b.ndim == 1:
        x_a = x.unsqueeze(-1)
    elif x.ndim == w1_b.ndim - 1:
        x_a = x.unsqueeze(-1)
    else:
        x_a = x
    return x_a, w1_b, b1_b, w2_b


@register_op("nn_monotone")
def _op_nn_monotone(x, w1, b1, w2, b2=None):
    """Strictly monotone 1-hidden-layer neural map: sum_h softplus(w2_h) * tanh(softplus(w1_h) * x + b1_h) (+ b2)."""
    x_a, w1_a, b1_a, w2_a = _nn_align_hidden(x, w1, b1, w2)
    h = torch.tanh(F.softplus(w1_a) * x_a + b1_a)
    out = (F.softplus(w2_a) * h).sum(dim=-1)
    if b2 is not None:
        if b2.ndim == 1 and out.ndim == 3 and b2.shape[0] == out.shape[-1]:
            b2 = b2.view(1, 1, -1)
        out = out + b2
    return out


@register_op("nn_mlp")
def _op_nn_mlp(x, w1, b1, w2, b2=None):
    """Smooth 1-hidden-layer neural map: sum_h w2_h * tanh(w1_h * x + b1_h) (+ b2)."""
    x_a, w1_a, b1_a, w2_a = _nn_align_hidden(x, w1, b1, w2)
    h = torch.tanh(w1_a * x_a + b1_a)
    out = (w2_a * h).sum(dim=-1)
    if b2 is not None:
        if b2.ndim == 1 and out.ndim == 3 and b2.shape[0] == out.shape[-1]:
            b2 = b2.view(1, 1, -1)
        out = out + b2
    return out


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
    """Recursively evaluate a serialized JSON AST node into a PyTorch float64 Tensor."""
    kind = node["kind"]
    if kind == "const":
        val_f = float(node["val"])
        ckey = (val_f, device)
        t_cached = _CONST_TENSOR_CACHE.get(ckey)
        if t_cached is None:
            t_cached = torch.tensor(val_f, dtype=torch.float64, device=device)
            if len(_CONST_TENSOR_CACHE) < 4096:
                _CONST_TENSOR_CACHE[ckey] = t_cached
        return t_cached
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
        if (
            l1_tensors is not None
            and target_node["kind"] == "var"
            and target_node["name"] in l1_tensors
            and idx_nodes[0]["kind"] == "var"
        ):
            if plate_var is not None and idx_nodes[0]["name"] != plate_var:
                raise ValueError(
                    f"eval_ast: Layer 1 latent '{target_node['name']}' indexed by "
                    f"'{idx_nodes[0]['name']}' does not match outcome unit plate '{plate_var}'"
                )
            base_l1 = l1_tensors[target_node["name"]]
            if len(idx_nodes) == 1:
                return base_l1
            if idx_nodes[1]["kind"] == "slice_all":
                return base_l1.unsqueeze(2) if base_l1.ndim == 3 else base_l1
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
        if fn == "log" and len(args) == 1 and isinstance(args[0], dict) and args[0].get("kind") == "call" and args[0].get("fn") == "cosh" and len(args[0].get("args", [])) == 1:
            inner_x = eval_ast(
                args[0]["args"][0], env, context=context, plate_var=plate_var,
                l1_tensors=l1_tensors, n_units=n_units, r_max=r_max, device=device,
            )
            return _op_log_cosh(inner_x)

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
            if context == "obs" and res.ndim == 1 and n_units is not None and res.shape[0] == n_units:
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
        if fn == "sum":
            return torch.sum(ev_args[0], dim=-1) if (context == "obs" and ev_args[0].ndim >= 4) else torch.sum(ev_args[0])
        if fn == "prod":
            return torch.prod(ev_args[0], dim=-1) if (context == "obs" and ev_args[0].ndim >= 4) else torch.prod(ev_args[0])
        if fn in OP_REGISTRY:
            return OP_REGISTRY[fn](*ev_args)
        raise ValueError(f"eval_ast: unsupported function '{fn}'. Registered ops: {sorted(OP_REGISTRY)}")

    raise ValueError(f"eval_ast: unknown AST node kind '{kind}'")
