#!/bin/bash
# S1：改過的 A3。TPPCM N 2000 × J 20，10 個節點，S0 之後的 worktree。
# 依序：RTMB 單執行緒（匯出資料、中心、參考值、計時）→ torch 1 執行緒 → torch 4 執行緒
# → 4 個 RTMB 行程同時各跑 N 500 × J 20（RTMB 4 工作者的估計，還沒有真的工作者實作）
S1=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/s1
RX=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_export.R
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JABA_SRC=${JABA_SRC:-/home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate}
ulimit -v 16000000
cd $S1
uptime > load.log
NP=2000 NI=20 OUT=$S1/big /usr/bin/time -v taskset -c 8 Rscript $RX > big/r.log 2>&1
uptime >> load.log
DATA_DIR=$S1/big /usr/bin/time -v taskset -c 8 Rscript louis_torch_s1.R st1 1 > big/torch_st1.log 2>&1
uptime >> load.log
DATA_DIR=$S1/big /usr/bin/time -v taskset -c 8-11 Rscript louis_torch_s1.R mt4 4 > big/torch_mt4.log 2>&1
uptime >> load.log
for k in 1 2 3 4; do
  NP=500 NI=20 OUT=$S1/q$k /usr/bin/time -v taskset -c $((7 + k)) Rscript $RX > q$k/r.log 2>&1 &
done
wait
uptime >> load.log
