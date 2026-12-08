#!/bin/bash
# resumable chain: r3 arms a,b,c sequentially then scoring. one GPU job at a time.
cd /home/paprika/jepresearch; C=$HOME/ext_repos/lewm_cache/heads
for a in a b c; do [ -f $C/r3${a}_last.pt ] || venv_gpu/bin/python -I -B -u src/r3_train.py $a --updates 10000 > results/r3_train_$a.log 2>&1; done
venv_gpu/bin/python -I -B -u src/r3_score.py > results/r3_score.log 2>&1
