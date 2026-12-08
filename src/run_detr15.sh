#!/bin/bash
# R2 step 2: detr15 (docs/11 R2). Resumable: skips if finished. One GPU job at a time.
cd /home/paprika/jepresearch; C=$HOME/ext_repos/lewm_cache/heads
[ -f $C/detr15_last.pt ] || venv_gpu/bin/python -I -B -u src/heads.py train detr15 --updates 10000 --init det.pt --out detr15 > results/heads_detr15.log 2>&1
