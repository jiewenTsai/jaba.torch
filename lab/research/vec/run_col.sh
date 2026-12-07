#!/bin/bash
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/vec
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 14000000
for a in "$@"; do
  /usr/bin/time -v taskset -c 0 timeout 900 Rscript colored.R $a > col_$a.log 2>&1
done
