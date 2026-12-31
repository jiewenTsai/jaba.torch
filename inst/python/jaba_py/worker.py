"""
EGM-Hardened Persistent Python PyTorch Subprocess Worker for pyjaba / jaba.torch.

Protections:
  1. OS-level fd-1 isolation BEFORE importing torch/numpy (thanks to PEP 562 lazy __init__.py).
  2. Linux PR_SET_PDEATHSIG(SIGTERM) to guarantee zero orphan workers after R fork() / _exit().
  3. Current RSS monitoring via /proc/self/statm on Linux (not monotonic ru_maxrss).
  4. Strict JSON (`allow_nan=False`), binary `result.bin`, and Schema v1.0 version handshake.
  5. Dynamic solver dispatch through `SOLVER_REGISTRY` (adding new solvers requires zero worker edits).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib.util
import io
import json
import math
import os
import platform
import signal
import sys
import traceback
import warnings
from typing import Any, Dict, Optional

# 1. OS-LEVEL FD-1 ISOLATION BEFORE ANY C-EXTENSION / TORCH IMPORT
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _enable_linux_pdeathsig() -> None:
    if platform.system() != "Linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


_enable_linux_pdeathsig()

# 2. Safe to import heavy numerical stack now (fd-1 is already isolated)
import numpy as np  # noqa: E402
import torch  # noqa: E402

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from . import SCHEMA_VERSION, __version__ as PYJABA_VERSION  # noqa: E402
from .engine import GLLVAMPyTorchEngine, SOLVER_REGISTRY, load_data_bin  # noqa: E402


def _send(obj: Dict[str, Any]) -> None:
    line = json.dumps(_sanitize_json_value(obj), allow_nan=False)
    _PROTO_OUT.write(line + "\n")
    _PROTO_OUT.flush()


def _get_rss_mb() -> Optional[float]:
    """Return current resident set size in MB (Linux /proc/self/statm; fallback resource)."""
    try:
        if platform.system() == "Linux" and os.path.exists("/proc/self/statm"):
            with open("/proc/self/statm", "r", encoding="utf-8") as fp:
                parts = fp.read().strip().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return round((rss_pages * page_size) / (1024.0 * 1024.0), 2)
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return round(rss / (1024.0 * 1024.0), 2)
        return round(rss / 1024.0, 2)
    except Exception:
        return None


def _sanitize_json_value(v: Any) -> Any:
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _sanitize_json_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sanitize_json_value(val) for val in v]
    return v


def _write_result_bin(bin_path: str, arrays: Dict[str, Optional[np.ndarray]]) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    offset = 0
    with open(bin_path, "wb") as bf:
        for name, arr in arrays.items():
            if arr is None:
                continue
            a = np.asarray(arr, dtype="<f8")
            raw = a.tobytes(order="F")
            bf.write(raw)
            manifest[name] = {
                "dtype": "float64",
                "order": "F",
                "shape": list(a.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
            offset += len(raw)
    return manifest


_LOADED_SOLVER_FILES: Dict[str, float] = {}


def _load_external_solver_file(solver_file: str) -> None:
    """Dynamically load (or reload on mtime change) an external Python solver plugin file."""
    abs_path = os.path.abspath(solver_file)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"External solver file not found: {abs_path}")
    mtime = os.path.getmtime(abs_path)
    if _LOADED_SOLVER_FILES == {abs_path: mtime}:  # another file may have registered the same name since
        return
    mod_name = f"jaba_py_plugin_{abs(hash((abs_path, mtime)))}"
    spec = importlib.util.spec_from_file_location(mod_name, abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for solver file: {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _LOADED_SOLVER_FILES.clear()
    _LOADED_SOLVER_FILES[abs_path] = mtime


_SAID = io.StringIO()  # stdout is the line to R, so what a plugin prints travels in the reply

_FIT_CACHE: Dict[str, Any] = {}
_FIT_COUNTER: int = 0


def _cache_laplace_fit(eng: Any, res: Any) -> Optional[str]:
    global _FIT_COUNTER
    if getattr(res, "_laplace_state", None) is None:
        return None
    _FIT_COUNTER += 1
    fid = f"fit_{os.getpid()}_{_FIT_COUNTER}"
    if len(_FIT_CACHE) >= 8:
        _FIT_CACHE.pop(next(iter(_FIT_CACHE)))
    _FIT_CACHE[fid] = (eng, res)
    return fid


def _handle_predict_curve(req: Dict[str, Any]) -> Dict[str, Any]:
    fid = req.get("fit_id")
    if not fid or fid not in _FIT_CACHE:
        raise RuntimeError(
            f"predict_curve: fit_id '{fid}' is not cached in the active worker "
            "(the worker may have been restarted or >8 newer fits were run). Fit again first."
        )
    eng, res = _FIT_CACHE[fid]
    outcome = req.get("outcome")
    theta = req.get("theta")
    level = float(req.get("level", 0.95))
    out_json_path = req["out"]
    out_bin_path = req.get("out_bin") or (out_json_path + ".bin")

    pred = eng.predict_curve(res, outcome=outcome, theta=theta, level=level)
    arrays_to_pack = {k: np.asarray(v, dtype=np.float64) for k, v in pred.items()}
    res_manifest = _write_result_bin(out_bin_path, arrays_to_pack)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pyjaba_version": PYJABA_VERSION,
        "keys": list(arrays_to_pack.keys()),
        "result_bin": os.path.basename(out_bin_path),
        "result_manifest": res_manifest,
    }
    with open(out_json_path, "w", encoding="utf-8") as of:
        json.dump(payload, of, allow_nan=False)
    return {
        "id": req.get("id"),
        "ok": True,
        "out": out_json_path,
        "out_bin": out_bin_path,
        "keys": list(arrays_to_pack.keys()),
        "rss_mb": _get_rss_mb(),
    }


def _handle_fit(req: Dict[str, Any], default_threads: int) -> Dict[str, Any]:
    spec_path = req["spec"]
    data_path = req["data"]
    out_json_path = req["out"]
    out_bin_path = req.get("out_bin") or (os.path.splitext(out_json_path)[0] + ".bin")
    method = str(req.get("method", "cvb"))
    args = req.get("args", {}) or {}
    solver_file = req.get("solver_file") or args.get("solver_file")
    _SAID.seek(0)
    _SAID.truncate()
    if solver_file:
        with contextlib.redirect_stdout(_SAID):
            _load_external_solver_file(str(solver_file))

    with open(spec_path, "r", encoding="utf-8") as sf:
        spec = json.load(sf)
    raw_data = load_data_bin(data_path, spec.get("data_manifest", {}))

    # the arguments of the engine; the solver gets the others and checks them
    args = {k: v for k, v in args.items() if v is not None and k not in ("python", "solver_file", "solver_name")}
    own = {k: args.pop(k) for k in ("n_points", "num_threads", "device") if k in args}
    eng = GLLVAMPyTorchEngine(spec, raw_data, **{"num_threads": default_threads, **own})
    with contextlib.redirect_stdout(_SAID):
        res = eng.fit(method=method, **args)
    fit_id = _cache_laplace_fit(eng, res)
    if fit_id is not None:
        res.diagnostics["fit_id"] = fit_id

    arrays_to_pack: Dict[str, Optional[np.ndarray]] = {
        "estimate": np.asarray(res.estimate, dtype=np.float64),
        "sd": np.asarray(res.sd, dtype=np.float64),
        "vcov": np.asarray(res.vcov, dtype=np.float64),
        "draws": np.asarray(res.draws, dtype=np.float64),
        "unit_mean": None if res.unit_mean is None else np.asarray(res.unit_mean, dtype=np.float64),
        "unit_sd": None if res.unit_sd is None else np.asarray(res.unit_sd, dtype=np.float64),
    }
    res_manifest = _write_result_bin(out_bin_path, arrays_to_pack)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "pyjaba_version": PYJABA_VERSION,
        "par_names": list(res.par_names),
        "log_evidence": float(res.log_evidence) if math.isfinite(res.log_evidence) else None,
        "converged": bool(res.converged),
        "diagnostics": _sanitize_json_value(res.diagnostics),
        "result_bin": os.path.basename(out_bin_path),
        "result_manifest": res_manifest,
    }
    with open(out_json_path, "w", encoding="utf-8") as of:
        json.dump(payload, of, allow_nan=False)

    return {
        "id": req.get("id"),
        "ok": True,
        "out": out_json_path,
        "out_bin": out_bin_path,
        "printed": _SAID.getvalue(),
        "log_evidence": payload["log_evidence"],
        "converged": payload["converged"],
        "fit_sec": payload["diagnostics"].get("fit_sec"),
        "rss_mb": _get_rss_mb(),
    }


def main() -> None:
    env_thr = max(1, int(os.environ.get("TORCH_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))))
    parser = argparse.ArgumentParser(description="pyjaba persistent PyTorch worker")
    parser.add_argument("--num-threads", type=int, default=env_thr, help="Intra-op CPU threads (default from env or 1)")
    parser.add_argument("--once", action="store_true", help="Run a single fit request and exit")
    parser.add_argument("--spec")
    parser.add_argument("--data")
    parser.add_argument("--out")
    parser.add_argument("--out-bin", default=None)
    parser.add_argument("--method", default="cvb")
    parser.add_argument("--n-points", type=int, default=11)
    parser.add_argument("--outer-method", default="auto")
    parser.add_argument("--outer-n-points", type=int, default=5)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--outer-draws", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1)
    cli_args = parser.parse_args()

    default_threads = max(1, int(cli_args.num_threads))
    torch.set_num_threads(default_threads)
    warnings.filterwarnings("ignore", category=UserWarning)

    if cli_args.once:
        reply = _handle_fit(
            {
                "id": 1,
                "spec": cli_args.spec,
                "data": cli_args.data,
                "out": cli_args.out,
                "out_bin": cli_args.out_bin,
                "method": cli_args.method,
                "args": {
                    "n_points": cli_args.n_points,
                    "outer_method": cli_args.outer_method,
                    "outer_n_points": cli_args.outer_n_points,
                    "draws": cli_args.draws,
                    "outer_draws": cli_args.outer_draws,
                    "seed": cli_args.seed,
                    "num_threads": default_threads,
                },
            },
            default_threads=default_threads,
        )
        _send(reply)
        return

    _send({
        "ok": True,
        "status": "ready",
        "pid": os.getpid(),
        "pyjaba_version": PYJABA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "module_path": os.path.dirname(os.path.abspath(__file__)),
        "solvers": sorted(SOLVER_REGISTRY.keys()),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "threads": default_threads,
        "rss_mb": _get_rss_mb(),
    })

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd", "")
            if cmd == "ping":
                _send({
                    "id": req_id,
                    "ok": True,
                    "pong": True,
                    "pid": os.getpid(),
                    "pyjaba_version": PYJABA_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "solvers": sorted(SOLVER_REGISTRY.keys()),
                    "rss_mb": _get_rss_mb(),
                })
            elif cmd == "shutdown":
                _send({"id": req_id, "ok": True, "bye": True})
                break
            elif cmd == "fit":
                reply = _handle_fit(req, default_threads=default_threads)
                _send(reply)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elif cmd == "predict_curve":
                reply = _handle_predict_curve(req)
                _send(reply)
                gc.collect()
            else:
                _send({"id": req_id, "ok": False, "error": f"Unknown worker command: '{cmd}'"})
        except Exception as exc:
            _send({
                "id": req_id,
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
                "printed": _SAID.getvalue(),
            })
            gc.collect()


if __name__ == "__main__":
    main()
