#!/bin/bash
# usage: run.sh script.R [timeout_s] ; one R process, single-threaded BLAS, 14 GB vmem cap
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NOT_CRAN=true
ulimit -v 14000000
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit
timeout "${2:-600}" Rscript "$1" "${@:3}"
