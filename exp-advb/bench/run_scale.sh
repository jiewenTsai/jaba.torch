#!/bin/bash
# 依序跑，每個設定一個行程
cd "$(dirname "$0")/.."
ulimit -v 16000000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 2000 10000 50000 200000; do
  for be in r tape; do
    timeout 3000 Rscript bench/scale.R $n $be 2000 "$1" 2>&1 | tail -1
  done
done
