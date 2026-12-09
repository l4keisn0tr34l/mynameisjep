#!/bin/bash
cd ~/jepresearch; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1; P=~/ext_repos/job7/venv/bin/python; date +%s > results/pc/job13/start.txt
for p in 0 1 2; do $P -I -B -u src/job13.py $p 3 > results/pc/job13/p$p.log 2>&1 & done; wait
$P -I -B -u src/job13.py summary > results/pc/job13/summary.log 2>&1; date +%s > results/pc/job13/end.txt; touch results/pc/job13/DONE_FLAG
