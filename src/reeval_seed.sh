#!/bin/bash
# usage: src/reeval_seed.sh SEED  (JOB_3): re-run the EVALUATION ONLY of an already trained seed with the corrected evaluator (per-member MSE + MC-dropout ensemble controls). Needs `git pull origin main` first.
cd "$(dirname "$0")/.."
S=$1; P="venv_gpu/bin/python -I -B -u src/heads.py"; mkdir -p results/pc/job3
$P eval --det det_s$S detc_s${S}_last detr_s${S}_last detres_s$S --flow flow_s$S --tag pc_s${S}_v2 > results/pc/job3/eval_s${S}_v2.log 2>&1
cp results/heads_pc_s${S}_v2.json results/pc/job3/
echo REEVAL_DONE_$S >> results/pc/job3/progress.txt
