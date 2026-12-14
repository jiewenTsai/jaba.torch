#!/usr/bin/env bash
# TE80：6 個模型 × 3 份資料，3 個行程平行
cd "$(dirname "$0")"
for m in twopl_J5 twopl_J20 rasch_sd_J5 grm_J5 ri_logit_n4 mirt2_J10; do for s in 1 2 3; do echo "$m $s"; done; done |
  xargs -P 3 -L 1 sh -c 'timeout 1800 Rscript laplace_bias_scan.R "$0" "$1" 2>&1 | grep -E "^(RESULT|Z)|Error" | sed "s/^Error/ERROR $0 $1:/"' > te80_scan.txt
echo DONE
