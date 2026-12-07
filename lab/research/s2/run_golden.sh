#!/bin/bash
# S2 step 4: classify the models built by the snapshot's test suite (one R process, cwd = snapshot)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 14000000
cd /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap
timeout 3600 Rscript /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_golden.R > /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_golden.log 2>&1
echo "exit status $?" >> /home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_golden.log
