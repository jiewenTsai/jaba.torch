#!/bin/bash
# 五個基準模式：對照組（現有新架構，lib37，method = "ml"）與新引擎（lib39），N 500 與 2000，單執行緒，同時最多 3 個行程
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LIB_REF=$1 LIB_NEW=$2
job() {
  ulimit -v 16000000
  if [ $1 = ref ]; then BN=$3 timeout 7200 Rscript bench/ref_sead.R $2 $LIB_REF out 2>&1 | grep -a "REF\|rror" | head -3
  else BN=$3 timeout 7200 Rscript bench/fit_models.R $2 1 $LIB_NEW out 2>&1 | grep -a "NEW\|rror\|rows: [a-z]" | sort -u | head -4; fi
}
export -f job
for n in 500 2000; do for m in rasch twopl grm a b; do echo "ref $m $n"; echo "new $m $n"; done; done | xargs -P 3 -I{} bash -c 'job {}'
