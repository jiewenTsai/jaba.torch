"""
The posterior as an optimisation problem: of all distributions q in a family, the one with the smallest

    expected loss of the data + distance from the prior

is the posterior when the family has every distribution, and the nearest member otherwise. The unknowns are in three layers, and
`variational()` takes one family for each. This module only chooses the solver; the solvers are those of the engine.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

from .engine import register_solver
from .solvers_cvb import solve_cvb
from .solvers_mml import solve_mml
from .solvers_vi import solve_iwvi

if TYPE_CHECKING:
    from .engine import FitResult, GLLVAMPyTorchEngine

#: (theta, parameters, hyper) -> solver. The first row with the families that were asked for is taken.
WAYS: Dict[Tuple[str, str, str], Callable[..., "FitResult"]] = {
    ("exact", "normal", "exact"): solve_cvb,
    ("exact", "point", "point"): solve_mml,
    ("normal", "point", "point"): solve_iwvi,
    ("normal", "normal", "exact"): solve_cvb,
}


def choose_way(d_theta: int, theta: Optional[str] = None, parameters: Optional[str] = None, hyper: Optional[str] = None) -> Tuple[str, str, str]:
    """The families of the three layers. What is not given follows from the number of continuous latents of a unit."""
    theta = theta or ("exact" if d_theta <= 3 else "normal")
    asked = (theta, parameters, hyper)
    for way in WAYS:
        if all(a is None or a == w for a, w in zip(asked, way)):
            return way
    show = lambda way: ", ".join(f'{k} = "{v}"' for k, v in zip(("theta", "parameters", "hyper"), way) if v is not None)
    raise ValueError(f"variational() has no way with {show(asked)}. It has: " + "; ".join(show(w) for w in WAYS) + ".")


@register_solver("variational")
def solve_variational(
    eng: GLLVAMPyTorchEngine, theta: Optional[str] = None, parameters: Union[None, str, Dict[str, str]] = None, hyper: Optional[str] = None,
    prior: bool = True, **settings: Any,
) -> FitResult:
    """Fit with one family for each layer: "exact" (every distribution: the layer is integrated out), "normal" or "point".

    `parameters` can name variables: {"b": "normal"} gives b a normal distribution and all others one point. Random effects, whose
    prior reads another parameter, always get one. `prior=False`, for parameters at one point, leaves their priors out: maximum
    likelihood.
    """
    named = dict(parameters) if isinstance(parameters, dict) else {}
    if any(v not in ("normal", "point") for v in named.values()):
        raise ValueError('variational(): each of `parameters` is "normal" or "point".')
    way = choose_way(eng.d_theta, theta, "point" if named else parameters, hyper)
    solver = WAYS[way]
    if way[1] == "normal" and not prior:
        raise ValueError('variational(prior = False) needs parameters = "point".')
    normal = [k for k, v in named.items() if v == "normal"]
    if way[0] == "normal" and (way[1] == "normal" or normal or not prior or any(eng.unknown_scale_vars)):
        # Nodes for each unit in place of the quadrature; the layers above are the same
        K = int(settings.pop("K", None) or 64)
        if K < 2:
            raise ValueError("variational(K = 1) has one point for all parameters, with their priors, and no random effects.")
        eng, solver = eng.sample_nodes(K, int(settings.get("seed", 1))), solve_cvb if way[1] == "normal" else solve_mml
    if solver is solve_mml:
        settings.update(prior=bool(prior), normal=normal)
    known = [k for k in inspect.signature(solver).parameters if k != "eng"]
    for k in settings:
        if k not in known:
            raise ValueError(f'variational() with theta = "{way[0]}" and parameters = "{way[1]}" does not use `{k}`; it has {", ".join(known)}.')
    res = solver(eng, **settings)
    res.diagnostics.update(zip(("theta", "parameters", "hyper"), way))
    return res
