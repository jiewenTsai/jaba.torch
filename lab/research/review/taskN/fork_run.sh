#!/bin/bash
# 依序跑 fork_repro.R 的各種組合；timeout 40 秒，exit 124 = 卡死。kill-after 確保子行程也清掉
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 12000000
: > fork_repro.log
for cfg in "none grad 1" "fwd grad 1" "grad fwd 1" "grad grad 1" "grad grad 4" "grad grad 1 interop1"; do
  taskset -c 6,7 timeout -k 5 40 Rscript fork_repro.R $cfg > tmp.out 2>&1
  ec=$?
  echo "== $cfg -> exit $ec" >> fork_repro.log
  cat tmp.out >> fork_repro.log
  sleep 1
done
rm -f tmp.out
