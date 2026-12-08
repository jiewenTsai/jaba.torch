#!/usr/bin/env bash
# run_sim.sh：6 個工作者（核 2–7，避開核 9），6 情境 × 100 次切成每段 10 次，輪流分給工作者
# 用法：bash run_sim.sh   （可重跑，已完成的 rep 會跳過）
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 16000000
mkdir -p logs
chunks=()
for cell in 3 6 1 2 4 5; do
  for from in $(seq 1 10 91); do
    chunks+=("$cell $from $((from + 9))")
  done
done
cores=(2 3 4 5 6 7)
for w in 0 1 2 3 4 5; do
  (
    for i in "${!chunks[@]}"; do
      if (( i % 6 == w )); then
        taskset -c "${cores[$w]}" Rscript sim.R ${chunks[$i]} >> "logs/worker$w.log" 2>&1
      fi
    done
    echo "worker $w done" >> "logs/worker$w.log"
  ) &
done
wait
echo "all done"
