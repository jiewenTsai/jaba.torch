#!/bin/bash
# S2 step 4b: build-only scan of the book examples (one R process)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 14000000
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2
timeout 3600 Rscript /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_books.R > /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_books.log 2>&1
echo "exit status $?" >> /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_books.log
