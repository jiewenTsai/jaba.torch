#!/bin/bash
# 用法：bash run.sh <script.R> [args...]；單執行緒 BLAS、16 GB 上限，輸出到 stdout
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JABA_SRC=${JABA_SRC:-/home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate}
export R_LIBS=${JT_RLIB:-/home/jw/R/x86_64-pc-linux-gnu-library/4.5}
ulimit -v 16000000
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch
Rscript "$@"
