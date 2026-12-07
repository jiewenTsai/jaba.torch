#!/bin/bash
# alternate hand-written and auto-generated torch louis (TPPCM), 3 rounds, single thread, core 0
D=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2
for r in 1 2 3; do
  bash $D/run.sh $D/louis_torch_hand.R hand_r$r 1 > $D/pair_hand_r$r.log 2>&1
  bash $D/run.sh $D/louis_auto.R tppcm r$r 1 > $D/pair_auto_r$r.log 2>&1
done
grep -H "fresh_fn_gr_median_s\|fresh_fn_only_median_s\|gr_abs" $D/pair_*.log
