#!/usr/bin/env bash
# Single Source of Truth (SSOT) sync script: pyjaba/src/pyjaba -> jaba.torch/inst/python/jaba_py
# Usage:
#   ./scripts/sync_pyjaba.sh [path/to/pyjaba]          # Sync core engine files + update checksums
#   ./scripts/sync_pyjaba.sh --check [path/to/pyjaba]  # Verify zero drift (for CI)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JABA_TORCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST_DIR="${JABA_TORCH_ROOT}/inst/python/jaba_py"
MANIFEST="${DEST_DIR}/.pyjaba_sync.sha256"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi

PYJABA_ROOT="${1:-$(cd "${JABA_TORCH_ROOT}/.." && pwd)/pyjaba}"
SRC_DIR="${PYJABA_ROOT}/src/pyjaba"

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "ERROR: pyjaba source directory not found: ${SRC_DIR}" >&2
  exit 1
fi

CORE_FILES=(
  "ast_eval.py"
  "core.py"
  "engine.py"
  "marginal.py"
  "ops.py"
  "rows.py"
  "shared_nodes.py"
  "plugin.py"
  "solvers_cvb.py"
  "solvers_mml.py"
  "solvers_vi.py"
  "sparse_hess.py"
  "variational.py"
  "worker.py"
)

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  DRIFT=0
  for f in "${CORE_FILES[@]}"; do
    if ! cmp -s "${SRC_DIR}/${f}" "${DEST_DIR}/${f}"; then
      echo "DRIFT DETECTED: ${f} differs between pyjaba and jaba.torch/inst/python/jaba_py" >&2
      DRIFT=1
    fi
  done
  diff -rq "${PYJABA_ROOT}/examples/plugins" "${JABA_TORCH_ROOT}/inst/plugins" -x __pycache__ >&2 || DRIFT=1
  if [[ -f "${MANIFEST}" ]]; then
    (cd "${DEST_DIR}" && sha256sum -c "$(basename "${MANIFEST}")" --quiet) || {
      echo "CHECKSUM MISMATCH against ${MANIFEST}" >&2
      DRIFT=1
    }
  fi
  if [[ "${DRIFT}" -ne 0 ]]; then
    exit 1
  fi
  echo "OK: jaba_py matches pyjaba SSOT across all ${#CORE_FILES[@]} core modules."
  exit 0
fi

mkdir -p "${JABA_TORCH_ROOT}/inst/plugins"
cp "${PYJABA_ROOT}"/examples/plugins/*.py "${JABA_TORCH_ROOT}/inst/plugins/"
for f in "${CORE_FILES[@]}"; do
  cp "${SRC_DIR}/${f}" "${DEST_DIR}/${f}"
done

(
  cd "${DEST_DIR}"
  sha256sum "${CORE_FILES[@]}" > "$(basename "${MANIFEST}")"
)

PYJABA_SHA="$(git -C "${PYJABA_ROOT}" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "Synced ${#CORE_FILES[@]} core modules from pyjaba (${PYJABA_SHA}) -> ${DEST_DIR}"
echo "Updated checksums in ${MANIFEST}"
