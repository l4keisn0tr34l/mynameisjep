#!/bin/bash
cd /home/paprika/jepresearch; PY=venv_gpu/bin/python
for s in 4 5 6 7 8 9 10 11; do $PY -I -B -u src/det_arms.py e4 --seed $s >> results/arms_train2.log 2>&1; done
echo SEEDS_DONE >> results/arms_train2.log
