#!/bin/bash
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 14000000
for d in f64 f32; do
  taskset -c 0 Rscript torch_dtype.R $d > dtype_$d.log 2>&1
done
Rscript -e 'a <- readRDS("dtype_f64.rds"); b <- readRDS("dtype_f32.rds"); cat(sprintf("J rel diff %.2e | H max rel diff %.2e | fn rel diff %.2e | outer gr abs diff %.2e (f64 gr max %.2e)\n", abs(a$j - b$j) / abs(a$j), max(abs(a$h - b$h)) / max(abs(a$h)), abs(a$fg[1] - b$fg[1]) / abs(a$fg[1]), max(abs(a$fg[-1] - b$fg[-1])), max(abs(a$fg[-1]))))' > dtype_cmp.log 2>&1
