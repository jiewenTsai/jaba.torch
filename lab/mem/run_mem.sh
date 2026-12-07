#!/bin/bash
# louis 磁帶記憶體：400 × 10（含運算數）、1000 × 20、2000 × 20，依序單核
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/mem
cat ../research/jax/r_head.R mem_tail.R > mem.R
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JABA_SRC=${JABA_SRC:-/home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate}
ulimit -v 16000000
NP=400 NI=10 TAG=n400j10 OPS=1 taskset -c 8 Rscript mem.R > mem_n400j10.log 2>&1
NP=1000 NI=20 TAG=n1000j20 taskset -c 8 Rscript mem.R > mem_n1000j20.log 2>&1
NP=2000 NI=20 TAG=n2000j20 taskset -c 8 Rscript mem.R > mem_n2000j20.log 2>&1
