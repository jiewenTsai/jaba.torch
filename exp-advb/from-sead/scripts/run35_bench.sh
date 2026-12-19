#!/bin/bash
# 2026-12-18：新版本（lumos 0.5.15 + jaba.torch 84c8feb，lib35）。模式 c 的整個擬合，基準的新架構臂重跑，最後 6 執行緒
S=<scratch>; B=$S/bench
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 B S
job() {
  ulimit -v 16000000
  case $1 in
    fitc) (cd $S/inv && BN=$2 LUMOS_UM_ROWS_INFO=1 timeout 7200 Rscript fit35.R c 1 all rows > out/L35_c_N$2.log 2>&1); echo "done fitc $2 exit $? $(grep RESULT $S/inv/out/L35_c_N$2.log) used $(grep -c 'rows: accurate' $S/inv/out/L35_c_N$2.log) back $(grep -c 'held fixed' $S/inv/out/L35_c_N$2.log)"; return ;;
  esac
  KIND=$1 BN=$3 timeout 7200 /usr/bin/time -v -o $B/log35/time_$1_$2_N$3.txt Rscript $B/sead35.R $2 > $B/log35/$1_$2_N$3.log 2>&1
  echo "done $1 $2 $3 exit $? | $(grep RESULT $B/log35/$1_$2_N$3.log) | maxrss $(grep Maximum $B/log35/time_$1_$2_N$3.txt | grep -o '[0-9]*')"
}
export -f job
{ echo "fitc 2000"; for N in 2000 500 10000; do for M in rasch twopl grm a b c; do NN=$N; [ "$M" = c ] && [ $N = 500 ] && NN=300; echo "seadad $M $NN"; done; done; } | xargs -P ${1:-2} -I{} bash -c 'job {}'
echo "SINGLE DONE $(date)"
for N in 2000 10000; do for M in rasch twopl grm a b c; do echo "seadad6 $M $N"; done; done | xargs -P 1 -I{} bash -c 'job {}'
echo "ALL DONE $(date)"
