#!/bin/bash
cd ~/jepresearch; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1; P=~/ext_repos/job7/venv/bin/python; date +%s > results/pc/job11/start11b.txt
for p in 0 1 2; do $P -I results/pc/job11/job11b.py $p 3 > results/pc/job11/b_part$p.log 2>&1 & done; wait
$P -I results/pc/job11/merge.py final > results/pc/job11/final11b.log 2>&1; touch results/pc/job11/DONE11b_FLAG
