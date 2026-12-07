#!/bin/bash
# usage: run.sh script.R [args]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 14000000
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2
timeout ${TMO:-1200} taskset -c 0 Rscript "$@"
