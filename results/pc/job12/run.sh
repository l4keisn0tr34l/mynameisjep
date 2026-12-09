#!/bin/bash
cd ~/jepresearch; export PYTHONWARNINGS=ignore; P=~/ext_repos/job7/venv/bin/python
date +%s > results/pc/job12/A_start.txt; $P -I -B -u src/job12.py A > results/pc/job12/A.log 2>&1; echo $? > results/pc/job12/A_exit.txt; date +%s > results/pc/job12/A_end.txt
date +%s > results/pc/job12/B_start.txt; $P -I -B -u src/job12.py B > results/pc/job12/B.log 2>&1; echo $? > results/pc/job12/B_exit.txt; date +%s > results/pc/job12/B_end.txt
