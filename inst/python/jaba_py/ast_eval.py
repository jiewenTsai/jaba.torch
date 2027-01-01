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
_INT_TYPES = (torch.int32, torch.int64, torch.int16, torch.int8)
BINARY = {"+": torch.add, "-": torch.sub, "*": torch.mul, "/": torch.div, "^": torch.pow, "pow": torch.pow}

OP_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {}
_CONST_TENSOR_CACHE: Dict[Tuple[float, Optional[torch.device]], torch.Tensor] = {}


def register_op(*names: str):
    """Register a custom AST function operator: fn(*ev_args) -> Tensor."""
    def _dec(fn: Callable[..., torch.Tensor]):
        for nm in names:
            OP_REGISTRY[nm] = fn
        return fn
    return _dec


@register_op(":")
def _op_range(a, b):  # an index such as x[1:J]
    return torch.arange(int(a), int(b) + 1, dtype=torch.float64)


# torch's own functions, under the names of R, BUGS and Stan
for _names, _fn in [
    ("exp", torch.exp), ("log", torch.log), ("sqrt", torch.sqrt), ("abs", torch.abs), ("neg", torch.neg),
    ("plogis ilogit expit inv_logit", torch.sigmoid), ("softplus", F.softplus), ("log1p", torch.log1p), ("expm1", torch.expm1),
    ("sin", torch.sin), ("cos", torch.cos), ("tan", torch.tan), ("atan", torch.atan), ("sinh", torch.sinh), ("cosh", torch.cosh),
    ("asinh", torch.asinh), ("tanh", torch.tanh), ("lgamma", torch.lgamma), ("mean", torch.mean),
]:
    register_op(*_names.split())(lambda x, _fn=_fn: _fn(x))  # one argument: torch's own extra ones (beta, dim) are not ours

# The same, held inside the domain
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

@register_op("asin")
def _op_asin(x): return torch.asin(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("acos")
def _op_acos(x): return torch.acos(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("acosh")
def _op_acosh(x): return torch.acosh(torch.clamp(x, min=1.0 + 1e-12))

@register_op("atanh")
def _op_atanh(x): return torch.atanh(torch.clamp(x, -1.0 + 1e-12, 1.0 - 1e-12))

@register_op("log_cosh")
def _op_log_cosh(x):
    # Smooth at 0: |x| + softplus(-2|x|) has the right value there but loses its second derivative
    return torch.logaddexp(x, -x) - math.log(2.0)

@register_op("gamma")
def _op_gamma(x): return torch.exp(torch.lgamma(x))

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


def _nn_hidden(x, w1, b1, w2, b2, positive: bool):
    """sum_h w2_h * tanh(w1_h * x + b1_h) (+ b2); with `positive`, softplus(w1) and softplus(w2) are the weights."""
    w1, b1, w2 = torch.broadcast_tensors(w1, b1, w2)
    if w1.ndim == 1 or x.ndim == w1.ndim - 1:
        x = x.unsqueeze(-1)
    h = torch.tanh((F.softplus(w1) if positive else w1) * x + b1)
    out = ((F.softplus(w2) if positive else w2) * h).sum(dim=-1)
    if b2 is not None:
        if b2.ndim == 1 and out.ndim == 3 and b2.shape[0] == out.shape[-1]:
            b2 = b2.view(1, 1, -1)
        out = out + b2
    return out


@register_op("nn_monotone")
def _op_nn_monotone(x, w1, b1, w2, b2=None):
    """Strictly monotone 1-hidden-layer neural map: sum_h softplus(w2_h) * tanh(softplus(w1_h) * x + b1_h) (+ b2)."""
    return _nn_hidden(x, w1, b1, w2, b2, positive=True)


@register_op("nn_mlp")
def _op_nn_mlp(x, w1, b1, w2, b2=None):
    """Smooth 1-hidden-layer neural map: sum_h w2_h * tanh(w1_h * x + b1_h) (+ b2)."""
    return _nn_hidden(x, w1, b1, w2, b2, positive=False)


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
    if t.dtype in _INT_TYPES:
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


def _to_0based_index_fast(
    idx_val: Any,
    dim_size: int,
    device: Optional[torch.device] = None,
    checked_flag: Optional[list] = None,
) -> torch.Tensor:
    """Zero-sync 1-based -> 0-based indexer after one-time bounds verification (torch.compile-safe)."""
    is_int = isinstance(idx_val, torch.Tensor) and idx_val.dtype in _INT_TYPES
    if checked_flag is not None and checked_flag[0] and is_int:
        return (idx_val - 1).to(torch.long)
    idx = _to_0based_index(idx_val, dim_size, device=device)
    if checked_flag is not None and is_int:
        checked_flag[0] = True
    return idx


def compile_ast_fn(
    node: Dict[str, Any],
    context: str = "obs",
    plate_var: Optional[str] = None,
    device: Optional[torch.device] = None,
    trusted_indices: bool = False,
) -> Callable[[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], Optional[int]], torch.Tensor]:
    """
    Compile a serialized JSON AST tree into a flat pre-bound PyTorch callable
    `fn(env, l1_tensors=None, n_units=None) -> Tensor`.

    Eliminates per-call AST dictionary traversal, operator registry lookups, and
    repeated `.item()` host syncs on static integer observation indices (enabling
    clean `torch.compile` capture without graph breaks).
    """
    kind = node["kind"]

    def sub(n: Dict[str, Any], context: str = context):
        return compile_ast_fn(n, context=context, plate_var=plate_var, device=device, trusted_indices=trusted_indices)

    if kind == "native":  # an opaque Python function; `args` lists its parents in the graph
        return node["fn"]

    if kind in ("const", "const_vec"):
        if kind == "const_vec":
            value = torch.tensor(node["val"], dtype=torch.float64, device=device)
        else:
            ckey = (float(node["val"]), device)
            value = _CONST_TENSOR_CACHE.get(ckey)
            if value is None:
                value = torch.tensor(ckey[0], dtype=torch.float64, device=device)
                if len(_CONST_TENSOR_CACHE) < 4096:
                    _CONST_TENSOR_CACHE[ckey] = value

        def _fn_const(env, l1_tensors=None, n_units=None):
            return value

        return _fn_const

    if kind == "var":
        nm = node["name"]

        def _fn_var(env, l1_tensors=None, n_units=None):
            v = env.get(nm)
            if v is not None:
                return v
            if l1_tensors is not None and nm in l1_tensors:
                return l1_tensors[nm]
            raise KeyError(f"eval_ast: unknown symbol '{nm}' (available: {sorted(env.keys())})")

        return _fn_var

    if kind == "index":
        target_node = node["target"]
        idx_nodes = node["idx"]
        n_idx = len(idx_nodes)
        both_vars = target_node["kind"] == "var" and n_idx >= 1 and idx_nodes[0]["kind"] == "var"
        t_name = target_node["name"] if both_vars else None
        i0_name = idx_nodes[0]["name"] if both_vars else None
        i1_is_slice = (n_idx >= 2 and idx_nodes[1]["kind"] == "slice_all")

        target_fn = sub(target_node, context="param")
        axis_fns = [None if ixn["kind"] == "slice_all" else sub(ixn) for ixn in idx_nodes]
        col_checked = [False] if trusted_indices else None
        axis_checked = [[False] if trusted_indices else None for _ in idx_nodes]

        def _fn_index(env, l1_tensors=None, n_units=None):
            if both_vars and l1_tensors is not None and t_name in l1_tensors:
                if plate_var is not None and i0_name != plate_var:
                    raise ValueError(
                        f"eval_ast: Layer 1 latent '{t_name}' indexed by "
                        f"'{i0_name}' does not match outcome unit plate '{plate_var}'"
                    )
                base_l1 = l1_tensors[t_name]
                if n_idx == 1:
                    return base_l1
                if i1_is_slice:
                    return base_l1.unsqueeze(2) if base_l1.ndim == 3 else base_l1
                col_ix = axis_fns[1](env, l1_tensors, n_units)
                col_0 = _to_0based_index_fast(col_ix, base_l1.shape[2], device=device, checked_flag=col_checked)
                if col_0.ndim == 0:
                    return base_l1[:, :, col_0].unsqueeze(-1)
                if col_0.ndim == 3:
                    col_exp = col_0.expand(base_l1.shape[0], base_l1.shape[1], col_0.shape[-1])
                    return torch.gather(base_l1, 2, col_exp)
                return base_l1[:, :, col_0]

            target_t = target_fn(env, l1_tensors, n_units)
            if target_t.ndim == 0 and n_idx == 1:
                iv = axis_fns[0](env, l1_tensors, n_units)
                idx0 = _to_0based_index_fast(iv, 1, device=device, checked_flag=axis_checked[0])
                return target_t.expand(idx0.shape)

            if n_idx == 1:
                af0 = axis_fns[0]
                if af0 is None:
                    return target_t[:]
                if target_t.ndim < 1:
                    raise IndexError(f"eval_ast: too many indices (1) for {target_t.ndim}D tensor")
                iv0 = af0(env, l1_tensors, n_units)
                return target_t[_to_0based_index_fast(iv0, target_t.shape[0], device=device, checked_flag=axis_checked[0])]

            py_idx = []
            for axis, af in enumerate(axis_fns):
                if af is None:
                    py_idx.append(slice(None))
                else:
                    iv = af(env, l1_tensors, n_units)
                    if axis >= target_t.ndim:
                        raise IndexError(f"eval_ast: too many indices ({n_idx}) for {target_t.ndim}D tensor")
                    py_idx.append(_to_0based_index_fast(iv, target_t.shape[axis], device=device, checked_flag=axis_checked[axis]))
            return target_t[tuple(py_idx)]

        return _fn_index

    if kind == "call":
        fn = node["fn"]
        args = node["args"]
        if (
            fn == "log"
            and len(args) == 1
            and isinstance(args[0], dict)
            and args[0].get("kind") == "call"
            and args[0].get("fn") == "cosh"
            and len(args[0].get("args", [])) == 1
        ):
            fn, args = "log_cosh", args[0]["args"]  # the form that does not overflow

        if fn == "%*%":
            lhs_fn, rhs_fn = sub(args[0]), sub(args[1], context="param")
            is_obs = (context == "obs")

            def _fn_matmul(env, l1_tensors=None, n_units=None):
                res = torch.matmul(lhs_fn(env, l1_tensors, n_units), rhs_fn(env, l1_tensors, n_units))
                if is_obs and res.ndim == 1 and n_units is not None and res.shape[0] == n_units:
                    return res.view(n_units, 1, 1)
                return res

            return _fn_matmul

        arg_fns = [sub(a) for a in args]

        if fn in BINARY:
            op, f0, f1 = BINARY[fn], arg_fns[0], arg_fns[1]

            def _fn_binary(env, l1_tensors=None, n_units=None):
                return op(*_align_binary(f0(env, l1_tensors, n_units), f1(env, l1_tensors, n_units), context=context, n_units=n_units))

            return _fn_binary

        if fn in ("sum", "prod"):
            reduce, f0 = getattr(torch, fn), arg_fns[0]
            is_obs = (context == "obs")

            def _fn_reduce(env, l1_tensors=None, n_units=None):
                v = f0(env, l1_tensors, n_units)
                return reduce(v, dim=-1) if (is_obs and v.ndim >= 4) else reduce(v)

            return _fn_reduce

        if fn in OP_REGISTRY:
            op_fn = OP_REGISTRY[fn]

            def _fn_op(env, l1_tensors=None, n_units=None):
                return op_fn(*[af(env, l1_tensors, n_units) for af in arg_fns])

            return _fn_op

        raise ValueError(f"eval_ast: unsupported function '{fn}'. Registered ops: {sorted(OP_REGISTRY)}")

    raise ValueError(f"eval_ast: unknown AST node kind '{kind}'")


def eval_ast(
    node: Dict[str, Any],
    env: Dict[str, torch.Tensor],
    context: str = "obs",
    plate_var: Optional[str] = None,
    l1_tensors: Optional[Dict[str, torch.Tensor]] = None,
    n_units: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Evaluate an expression once. For repeated use keep the function that `compile_ast_fn()` returns."""
    return compile_ast_fn(node, context=context, plate_var=plate_var, device=device)(env, l1_tensors, n_units)


# --- What an expression reads and how: from its form, never from trial values ---

def ast_children(node: Any) -> list:
    if not isinstance(node, dict):
        return []
    return [node.get("target"), *(node.get("args") or []), *(node.get("idx") or [])]


def ast_names(node: Any) -> set:
    """Variables an expression reads (its parents in the graph)."""
    own = {str(node["name"])} if isinstance(node, dict) and node.get("kind") == "var" else set()
    return own.union(*(ast_names(c) for c in ast_children(node)))


def ast_linear_in(node: Any, names: set) -> bool:
    """Is the expression linear in the variables `names`, taken together? A product of two terms that read them is not."""
    if not (ast_names(node) & names) or node["kind"] == "var":
        return True
    args = node.get("args") or []
    hit = [bool(ast_names(a) & names) for a in args]
    if node["kind"] == "index":
        return not any(ast_names(i) & names for i in node["idx"]) and ast_linear_in(node["target"], names)
    fn = node.get("fn") if node["kind"] == "call" else None
    if fn in ("*", "%*%", "inprod") and sum(hit) != 1:
        return False
    if fn in ("/", "^", "pow") and (hit[1] or (fn != "/" and args[1] != {"kind": "const", "val": 1})):
        return False
    return fn in ("+", "-", "neg", "*", "%*%", "inprod", "/", "^", "pow", "sum", "mean", "c", "cbind", "rowSums", "colSums", "t") and all(
        ast_linear_in(a, names) for a in args
    )
