#!/usr/bin/env bash
# TE81：d = 2,3,4；參照 AGHQ q = 15/9/6；對手 laplace、aghq q = 2,3,4、is K = 10,30,100
cd "$(dirname "$0")"
out=te81_results.csv
echo "d,method,qk,seed,dseed,sec,evals,nodes,ll_gap,max_z,max_z_a,max_z_b,max_z_r,rss_kb" > $out
run() { r=$( { /usr/bin/time -f "RSS=%M" timeout 3600 Rscript mirt_aghq_vs_is.R "$@" 2>&1; } | tr '\n' ' ');
        line=$(echo "$r" | grep -oE "^[0-9]+,[a-z]+,[^ ]+|[ ][0-9]+,[a-z]+,[^ ]+" | tail -1 | tr -d ' ');
        rss=$(echo "$r" | grep -oE "RSS=[0-9]+" | tail -1 | cut -d= -f2);
        if [ -n "$line" ]; then echo "$line,$rss"; else echo "# FAIL $*: $(echo $r | tail -c 300)"; fi; }
export -f run
# phase 1：參照
for D in 2 3 4; do q=$([ $D = 2 ] && echo 15 || ([ $D = 3 ] && echo 9 || echo 6)); for ds in 1 2 3; do echo "$D ref $q 1 $ds"; done; done |
  xargs -P 2 -L 1 bash -c 'run "$@"' _ >> $out
# phase 2
for D in 2 3 4; do for ds in 1 2 3; do
  echo "$D laplace 0 1 $ds"
  for q in 2 3 4; do echo "$D aghq $q 1 $ds"; done
  for K in 10 30 100; do echo "$D is $K 1 $ds"; done
done; for s in 2 3; do for K in 10 30 100; do echo "$D is $K $s 1"; done; done; done |
  xargs -P 3 -L 1 bash -c 'run "$@"' _ >> $out
echo DONE
