"""
EGM-Hardened Persistent NDJSON Subprocess Worker (+ --once CLI mode) for jaba.torch v1.0.0.

Safety guarantees:
  1. Duplicates OS fd 1 into a private protocol channel and redirects fd 1 -> fd 2 BEFORE importing
     PyTorch/OpenMP/BLAS so native C/C++ stdout chatter can NEVER corrupt NDJSON framing.
  2. Installs Linux PR_SET_PDEATHSIG(SIGTERM) so forked mclapply/SimDesign children exiting via
     C `_exit()` NEVER leave orphan Python workers behind.
  3. Caps PyTorch intra-op and interop threads immediately after import.
  4. Writes dense float64 outputs (`draws`, `vcov`, `unit_mean`, `unit_sd`) to a lossless little-endian
     Fortran-order `result.bin` and strictly sanitizes all JSON metadata with `allow_nan=False`.
  5. Echoes monotonic request `id`, frees tensors & runs `gc.collect()` in `finally:`, clears
     exception tracebacks, and reports worker RSS (MB) for periodic recycling.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import platform
import signal
import sys
import traceback
import warnings
from typing import Any, Dict, Optional

# 1. Isolate OS fd 1 BEFORE importing numpy/scipy/torch (native C/OpenMP writes go to stderr!)
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)

# 2. Ensure parent death kills worker on Linux even across C _exit() from parallel::mclapply
if platform.system() == "Linux":
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _PR_SET_PDEATHSIG = 1
        _libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM))
    except Exception:
        pass

warnings.filterwarnings("default")
_orig_showwarning = warnings.showwarning


def _stderr_showwarning(message, category, filename, lineno, file=None, line=None):
    _orig_showwarning(message, category, filename, lineno, file=sys.stderr, line=line)


warnings.showwarning = _stderr_showwarning

import numpy as np  # noqa: E402
import torch  # noqa: E402

# 3. Apply thread caps immediately after torch import (before any tensor/BLAS op)
_init_thr = max(1, int(os.environ.get("TORCH_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))))
torch.set_num_threads(_init_thr)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from .engine import GLLVAMPyTorchEngine, load_data_bin  # noqa: E402


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None so strict RFC-8259 allow_nan=False never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return obj


def _get_rss_mb() -> float:
    try:
        import resource
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes
        return rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0
    except Exception:
        return 0.0


def _send(obj: Dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(_sanitize_json(obj), allow_nan=False) + "\n")
    _PROTO_OUT.flush()


def _write_result_bin(bin_path: str, arrays: Dict[str, Optional[np.ndarray]]) -> Dict[str, Any]:
    """Write float64 arrays in little-endian Fortran column-major order for fast zero-copy R readBin()."""
    manifest: Dict[str, Any] = {}
    offset = 0
    with open(bin_path, "wb") as f:
        for name, arr in arrays.items():
            if arr is None:
                continue
            a = np.asarray(arr, dtype=np.dtype("<f8"))
            raw = a.ravel(order="F").tobytes()
            f.write(raw)
            manifest[name] = {
                "dtype": "float64",
                "order": "F",
                "shape": [int(s) for s in a.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
            offset += len(raw)
    return manifest


def run_fit_request(req: Dict[str, Any]) -> Dict[str, Any]:
    eng = None
    res = None
    try:
        with open(req["spec"], "r", encoding="utf-8") as f:
            spec = json.load(f)
        raw_data = load_data_bin(req["data"], spec.get("data_manifest", {}))

        method = str(req.get("method", "cvb"))
        args = req.get("args") or {}
        n_gh = int(args["points"]) if args.get("points") is not None else 11
        threads = int(args["threads"]) if args.get("threads") is not None else _init_thr
        device = str(args.get("device") or "cpu")

        eng = GLLVAMPyTorchEngine(spec, raw_data, n_gh=n_gh, threads=threads, device=device)
        res = eng.fit(
            method=method,
            outer_method=str(args.get("outer_method") or "auto"),
            outer_gh=int(args["outer_gh"]) if args.get("outer_gh") is not None else 5,
            S_draws=int(args["S"]) if args.get("S") is not None else 1000,
            M_psis=int(args["M"]) if args.get("M") is not None else 800,
            k_stop=float(args["k_stop"]) if args.get("k_stop") is not None else 0.7,
            K=int(args["K"]) if args.get("K") is not None else 16,
            batch=int(args["batch"]) if args.get("batch") is not None else 500,
            steps=int(args["steps"]) if args.get("steps") is not None else 600,
            lr=float(args["lr"]) if args.get("lr") is not None else 0.04,
            seed=int(args["seed"]) if args.get("seed") is not None else 1,
        )

        out_json = req["out"]
        out_bin = req.get("out_bin")
        if out_bin:
            res_manifest = _write_result_bin(
                out_bin,
                {
                    "estimate": res.estimate,
                    "sd": res.sd,
                    "vcov": res.vcov,
                    "draws": res.draws,
                    "unit_mean": res.unit_mean,
                    "unit_sd": res.unit_sd,
                },
            )
            payload = {
                "par_names": res.par_names,
                "log_evidence": res.log_evidence,
                "converged": res.converged,
                "result_manifest": res_manifest,
                "diagnostics": res.diagnostics,
            }
        else:
            payload = {
                "par_names": res.par_names,
                "estimate": res.estimate.tolist(),
                "sd": res.sd.tolist(),
                "vcov": res.vcov.tolist(),
                "draws": res.draws.tolist(),
                "log_evidence": res.log_evidence,
                "converged": res.converged,
                "unit_mean": res.unit_mean.tolist() if res.unit_mean is not None else [],
                "unit_sd": res.unit_sd.tolist() if res.unit_sd is not None else [],
                "diagnostics": res.diagnostics,
            }

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(_sanitize_json(payload), f, allow_nan=False)

        return {
            "ok": True,
            "id": req.get("id"),
            "fit_sec": res.diagnostics.get("fit_sec"),
            "rss_mb": _get_rss_mb(),
        }
    finally:
        del eng, res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="jaba.torch persistent PyTorch NDJSON worker (or --once CLI)")
    parser.add_argument("--once", action="store_true", help="Run a single fit request and exit")
    parser.add_argument("--spec")
    parser.add_argument("--data")
    parser.add_argument("--out")
    parser.add_argument("--out-bin", default=None)
    parser.add_argument("--method", default="cvb")
    parser.add_argument("--points", type=int, default=11)
    parser.add_argument("--outer-method", default="auto")
    parser.add_argument("--outer-gh", type=int, default=5)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--m-psis", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1)
    cli_args = parser.parse_args()

    if cli_args.once:
        reply = run_fit_request({
            "id": 1,
            "spec": cli_args.spec,
            "data": cli_args.data,
            "out": cli_args.out,
            "out_bin": cli_args.out_bin,
            "method": cli_args.method,
            "args": {
                "points": cli_args.points,
                "outer_method": cli_args.outer_method,
                "outer_gh": cli_args.outer_gh,
                "S": cli_args.draws,
                "M": cli_args.m_psis,
                "seed": cli_args.seed,
            },
        })
        _send(reply)
        return

    _send({
        "ok": True,
        "status": "ready",
        "pid": os.getpid(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "python": sys.executable,
        "threads": _init_thr,
    })

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd")
            if cmd == "ping":
                _send({"ok": True, "id": req_id, "status": "alive", "pid": os.getpid(), "rss_mb": _get_rss_mb()})
            elif cmd == "shutdown":
                _send({"ok": True, "id": req_id, "status": "bye"})
                break
            elif cmd == "fit":
                _send(run_fit_request(req))
            else:
                _send({"ok": False, "id": req_id, "error": f"Unknown worker command: {cmd}"})
        except BaseException as exc:
            tb = traceback.format_exc(limit=8)
            exc.__traceback__ = None
            _send({"ok": False, "id": req_id, "error": str(exc), "traceback": tb})
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                break


if __name__ == "__main__":
    main()
