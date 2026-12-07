#!/bin/bash
cd /home/paprika/jepresearch
while pgrep -f "src/run_heads2.sh" > /dev/null; do sleep 20; done
venv_gpu/bin/python -I -B -u src/heads.py aleatoric --det det --flow flow > results/heads_aleatoric.log 2>&1
echo ALLDONE >> results/heads_aleatoric.log
