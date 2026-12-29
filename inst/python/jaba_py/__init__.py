"""
Bundled Python PyTorch 3-layer GLLVAM engine for jaba.torch (synced from pyjaba).

PEP 562 lazy imports ensure `python -m jaba_py.worker` isolates OS fd-1 and sets
Linux PR_SET_PDEATHSIG *before* torch/numpy/scipy are loaded.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.2.0"
SCHEMA_VERSION = "1.0"

_LAZY_EXPORTS = {
    "FitResult": (".engine", "FitResult"),
    "GLLVAMPyTorchEngine": (".engine", "GLLVAMPyTorchEngine"),
    "load_data_bin": (".engine", "load_data_bin"),
    "validate_spec": (".engine", "validate_spec"),
    "SOLVER_REGISTRY": (".engine", "SOLVER_REGISTRY"),
    "register_solver": (".engine", "register_solver"),
    "solver": (".plugin", "solver"),
    "variational_objective": (".plugin", "variational_objective"),
    "VariationalProblem": (".plugin", "VariationalProblem"),
    "VariationalContext": (".plugin", "VariationalContext"),
    "PRIOR_REGISTRY": (".ops", "PRIOR_REGISTRY"),
    "register_prior": (".ops", "register_prior"),
    "OUTCOME_REGISTRY": (".ops", "OUTCOME_REGISTRY"),
    "register_outcome": (".ops", "register_outcome"),
    "BIJECTOR_REGISTRY": (".ops", "BIJECTOR_REGISTRY"),
    "register_bijector": (".ops", "register_bijector"),
    "OP_REGISTRY": (".ast_eval", "OP_REGISTRY"),
    "register_op": (".ast_eval", "register_op"),
    "psis_smooth_log_weights": (".ops", "psis_smooth_log_weights"),
    "gh_rule_standard_normal": (".ops", "gh_rule_standard_normal"),
    "gh_grid_nd": (".ops", "gh_grid_nd"),
}

__all__ = ["__version__", "SCHEMA_VERSION", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
