#!/bin/bash
cd ~/jepresearch; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1; P=~/ext_repos/job7/venv/bin/python; date +%s > results/pc/job11/start.txt
for p in 0 1 2; do $P -I results/pc/job11/job11.py $p 3 > results/pc/job11/part$p.log 2>&1 & done
while [ ! -f results/pc/job11/part0_step1.npz ] || [ ! -f results/pc/job11/part1_step1.npz ] || [ ! -f results/pc/job11/part2_step1.npz ]; do sleep 5; done
$P -I results/pc/job11/merge.py gate > results/pc/job11/gate.log 2>&1
wait
$P -I results/pc/job11/merge.py final > results/pc/job11/final.log 2>&1; touch results/pc/job11/DONE_FLAG
