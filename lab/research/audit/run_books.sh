#!/bin/bash
# Build-only structure probe of every book script, one R process at a time, 600 s per script
A=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit
B=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap/bench/books
mkdir -p $A/books_log
for f in $B/*/*.R; do
  name=$(basename $(dirname $f))__$(basename $f .R)
  if [ -f $A/books_log/$name.done ]; then continue; fi
  echo "== $name $(date +%T)"
  bash $A/run.sh $A/books_audit.R 600 $f > $A/books_log/$name.log 2>&1
  echo "exit $?" >> $A/books_log/$name.log
  tail -1 $A/books_log/$name.log
  touch $A/books_log/$name.done
done
