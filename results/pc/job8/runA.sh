#!/bin/bash
cd ~/jepresearch; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; P=~/ext_repos/job7/venv/bin/python
date +%s > results/pc/job8/A_start.txt
for s in 2 3 4; do ( t=$(date +%s); $P -I -B src/shortcut_gate1.py $s --steps 100000 --mode shortcut --pboot 0.25 > results/pc/job8/gate1_shortcut_seed$s.json 2> results/pc/job8/gate1_shortcut_seed$s.err; echo $(( $(date +%s)-t )) > results/pc/job8/time_shortcut_seed$s.txt ) & done; wait
for s in 1 2 3 4; do ( t=$(date +%s); $P -I -B src/shortcut_gate1.py $s --steps 20000 --mode flow > results/pc/job8/gate1_flow_seed$s.json 2> results/pc/job8/gate1_flow_seed$s.err; echo $(( $(date +%s)-t )) > results/pc/job8/time_flow_seed$s.txt ) & done; wait
touch results/pc/job8/A_DONE
