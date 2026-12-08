#!/bin/bash
# waits for FM to finish, then trains E4 (4 members) and HG one at a time, then runs the gate-21 dry run. One GPU job at a time.
cd /home/paprika/jepresearch; PY=venv_gpu/bin/python
while [ ! -f $HOME/ext_repos/lewm_cache/heads/fm_matched_last.pt ]; do sleep 60; done; sleep 20
for s in 0 1 2 3; do $PY -I -B -u src/det_arms.py e4 --seed $s >> results/arms_train.log 2>&1; done
$PY -I -B -u src/det_arms.py hg >> results/arms_train.log 2>&1
$PY -I -B -u src/r4_score.py --set gate21 --arms O,FM4,E4,HG > results/r4_gate21.log 2>&1
echo CHAIN_DONE >> results/arms_train.log
