#!/bin/bash
# torch 分批：N 2000 × J 20。依序：原本（1 批、one-hot）、1 批、4 批、8 批、8 批 + gc 門檻 256 MB、16 批 + gc 256、8 批 + gc 256 4 執行緒
S1=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/s1
cd $S1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DATA_DIR=$S1/big
ulimit -v 16000000
run() {
  tag=$1; shift
  env "$@" /usr/bin/time -v taskset -c $CORES Rscript louis_torch_chunk.R $tag $THR > big/chunk_$tag.log 2>&1
}
CORES=8 THR=1
run c1_tan CHUNKS=1 TAN=1
run c1 CHUNKS=1
run c4 CHUNKS=4
run c8 CHUNKS=8
run c8_gc CHUNKS=8 GC_MB=256
run c16_gc CHUNKS=16 GC_MB=256
CORES=8-11 THR=4
run c8_gc_mt4 CHUNKS=8 GC_MB=256
