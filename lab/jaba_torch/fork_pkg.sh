# fork_pkg.R 的三種設定，各 40 秒逾時（exit 124 = 卡死）
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch
echo "# $(date -Is) taskset 8,9"
for cfg in "1 4 0" "1 1 1" "0 1 1"; do
  echo "== wrap threads presched: $cfg"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS=/home/jw/R/x86_64-pc-linux-gnu-library/4.5 timeout 40 taskset -c 8,9 Rscript lab/jaba_torch/fork_pkg.R $cfg 2>&1 | grep -v "^ℹ"
  echo "exit ${PIPESTATUS[0]}"
done
