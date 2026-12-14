#!/usr/bin/env bash
# TE79 格點：先 exact 寫參照，再平行跑其他設定；每列加上峰值記憶體（KB）
cd "$(dirname "$0")"
out=te79_results.csv
echo "case,method,K,seed,dseed,sec,evals,obj,exact_at_hat,gap_ll,ds,max_da,max_db,khat_mean,khat_gt07,diag,rss_kb" > $out
one() { # case method K seed dseed diag
  r=$( { /usr/bin/time -f "RSS=%M" timeout 1200 Rscript is_laplace_bias.R "$@" ; } 2>&1 )
  line=$(echo "$r" | grep -E "^(rasch5|twopl5)," | tail -1); rss=$(echo "$r" | grep -oE "RSS=[0-9]+" | tail -1 | cut -d= -f2)
  [ -n "$line" ] && echo "$line,$6,$rss" || echo "FAIL $*: $(echo "$r" | grep -m1 Error)" >&2
}
export -f one
for c in rasch5 twopl5; do for d in 1 2 3; do one $c exact 0 1 $d 0; done; done >> $out
{
for c in rasch5 twopl5; do for d in 1 2 3; do
  echo "$c laplace 0 1 $d 0"; echo "$c laplace 0 1 $d 1"
  for K in 5 20 100; do echo "$c is $K 1 $d 0"; done
done
for K in 5 20; do for s in 2 3; do echo "$c is $K $s 1 0"; done; done
done
} | xargs -P 3 -L 1 bash -c 'one "$@"' _ >> $out
echo DONE >&2
