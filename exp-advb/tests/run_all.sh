#!/bin/bash
# exp-advb 全套回歸。用法（在 exp-advb 資料夾）：
#   LIB=<裝了修改版 lumos 的 library> REF_LIB=<裝了現有 jaba.torch 的 library> bash tests/run_all.sh > suite.log 2>&1
#   LUMOS_SRC=<修改版 lumos 的原始碼資料夾>（給 lumos 自己的測試用，可省略）
# 判讀：grep -c '^PASS' 與 grep '^FAIL'。2026-12-20 在 lumos22 上是 PASS 160、FAIL 0，lumos 測試 928 過、0 失敗、1 略過
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 16000000
: "${LIB:?give LIB, the library with the patched lumos}"
export ADVB_LIB="$LIB" ADVB_REF_LIB="${REF_LIB:-}"
for t in engine psi se flow cpp cpp_family post tape flow_full robust gen_flow gen2 nodes m35 review2 halton c cut learned2 iwvi hess_fixed audit_fixes mala; do
  echo "######## check_$t"
  A="$LIB"
  case $t in engine|psi|se|flow) A="";; esac
  Rscript tests/check_$t.R $A 2>&1 | grep -a "^PASS\|^FAIL\|^Error\|rror:" | cut -c1-260
done
if [ -n "$REF_LIB" ]; then
  echo "######## check_gen"
  BN=500 Rscript tests/check_gen.R "$LIB" "$REF_LIB" 2>&1 | grep -a "^PASS\|^FAIL\|^Error\|rror:" | cut -c1-260
fi
if [ -n "$LUMOS_SRC" ]; then
  echo "######## lumos tests"
  Rscript -e ".libPaths(c('$LIB', .libPaths())); library(testthat); library(lumos); r <- as.data.frame(test_dir('$LUMOS_SRC/tests/testthat', reporter = 'silent', stop_on_failure = FALSE, load_package = 'none')); cat(sprintf('files %d | tests %d | passed %d | failed %d | errors %d | skipped %d\n', length(unique(r\$file)), nrow(r), sum(r\$passed), sum(r\$failed), sum(r\$error), sum(r\$skipped)))" 2>&1 | tail -3
fi
echo "######## done"
