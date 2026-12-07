#!/bin/bash
# usage: src/run_heads_seed.sh SEED   (JOB_1 on the PC). Resumable; one GPU job at a time. Names get suffix _s$SEED.
cd "$(dirname "$0")/.."
S=$1; P="venv_gpu/bin/python -I -B -u src/heads.py"; C=~/ext_repos/lewm_cache/heads; mkdir -p results/pc/job1
[ -f $C/det_s${S}_last.pt ]    || $P train det    --updates 30000 --seed $S --out det_s$S    > results/pc/job1/det_s$S.log 2>&1
[ -f $C/flow_s${S}_last.pt ]   || $P train flow   --updates 30000 --seed $S --out flow_s$S   > results/pc/job1/flow_s$S.log 2>&1
[ -f $C/detres_s${S}_last.pt ] || $P train detres --updates 30000 --seed $S --out detres_s$S > results/pc/job1/detres_s$S.log 2>&1
[ -f $C/detc_s${S}_last.pt ]   || $P train detc   --updates 10000 --seed $S --init det_s$S.pt --out detc_s$S > results/pc/job1/detc_s$S.log 2>&1
[ -f $C/detr_s${S}_last.pt ]   || $P train detr   --updates 10000 --seed $S --init det_s$S.pt --out detr_s$S > results/pc/job1/detr_s$S.log 2>&1
$P eval --det det_s$S detc_s${S}_last detr_s${S}_last detres_s${S}_last --flow flow_s$S --tag pc_s$S > results/pc/job1/eval_s$S.log 2>&1
cp results/heads_pc_s$S.json results/pc/job1/ 2>/dev/null
$P aleatoric --det det_s$S --flow flow_s$S > results/pc/job1/aleatoric_s$S.log 2>&1
cp results/heads_aleatoric.json results/pc/job1/aleatoric_s$S.json 2>/dev/null
echo DONE_SEED_$S >> results/pc/job1/progress.txt
