#!/bin/bash
# T1 檢查 N 2000 × J 20：8 批、16 批（單執行緒），8 批 4 執行緒，依序跑
D=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch
B=/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/s1/big
cd $D
uptime > check_big_load.log
/usr/bin/time -v taskset -c 8 bash run.sh t1_check.R $B 8 1 big_c8 > check_big_c8.log 2>&1
/usr/bin/time -v taskset -c 8 bash run.sh t1_check.R $B 16 1 big_c16 > check_big_c16.log 2>&1
/usr/bin/time -v taskset -c 8-11 bash run.sh t1_check.R $B 8 4 big_c8_mt4 > check_big_c8_mt4.log 2>&1
uptime >> check_big_load.log
