#!/bin/bash
cd "$(dirname "$0")/.."
ulimit -v 16000000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for kind in fixed psi; do
  for n in 2000 10000 50000 200000; do
    for th in 1 6; do
      timeout 3000 Rscript bench/scale_cpp.R $n $kind 2000 $th "$1" 2>&1 | tail -1
    done
  done
done
