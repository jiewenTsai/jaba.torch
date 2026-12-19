#!/bin/bash
# golden 的產生器涵蓋範圍：4 個行程，再跑一次 ψ 層逐元素的版本，最後合併
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 16000000
for k in 0 1 2 3; do
  Rscript gen_scan.R $k 4 gen_part_$k.csv gen_part_$k.log 2> gen_part_$k.log > /dev/null &
done
wait
GEN_ROWS=0 Rscript gen_scan.R 0 1 gen_exact.csv gen_exact.log 2> gen_exact.log > /dev/null
Rscript gen_merge.R > gen_merge.log 2>&1
echo scan done
