#!/bin/bash
S=$1; N=$2; cd "$(dirname "$0")"
for c in 1.0 0.0; do OMP_NUM_THREADS=1 ../venv/bin/python tsf.py --seed $S --steps $N --cons $c --name tsf_cons$c > ../results/TSF_cons${c}_s$S.json 2>/dev/null & done; wait
