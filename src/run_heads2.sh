#!/bin/bash
# stage 2 (after run_heads.sh finished): DET-res confound control, then its evaluation. Resumable.
cd /home/paprika/jepresearch
while pgrep -f "src/run_heads.sh" > /dev/null; do sleep 20; done
P="venv_gpu/bin/python -I -B -u src/heads.py"; C=~/ext_repos/lewm_cache/heads
[ -f $C/detres_last.pt ] || $P train detres --updates 30000 --out detres > results/heads_detres.log 2>&1
$P eval --det detres --tag detres > results/heads_eval_detres.log 2>&1
echo ALLDONE >> results/heads_eval_detres.log
