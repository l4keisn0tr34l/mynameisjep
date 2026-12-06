#!/bin/bash
# resumable sequential pre-registered head experiment (BRIEF23). Skips arms whose *_last.pt exists.
cd /home/paprika/jepresearch
while pgrep -f cache_pool.py > /dev/null; do sleep 20; done
P="venv_gpu/bin/python -I -B -u src/heads.py"; C=~/ext_repos/lewm_cache/heads
[ -f $C/det_last.pt ]  || $P train det  --updates 30000 --out det  > results/heads_det.log 2>&1
[ -f $C/flow_last.pt ] || $P train flow --updates 30000 --out flow > results/heads_flow.log 2>&1
[ -f $C/detc_last.pt ] || $P train detc --updates 10000 --init det.pt --out detc > results/heads_detc.log 2>&1
[ -f $C/detr_last.pt ] || $P train detr --updates 10000 --init det.pt --out detr > results/heads_detr.log 2>&1
$P eval --det det detc_last detr_last --flow flow --tag main > results/heads_eval.log 2>&1
$P aleatoric --det det --flow flow > results/heads_aleatoric.log 2>&1
echo ALLDONE >> results/heads_aleatoric.log
