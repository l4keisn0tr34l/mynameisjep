#!/bin/bash
cd "$(dirname "$0")/.."
for m in det diff; do for s in 1 2 3; do OMP_NUM_THREADS=1 ./venv/bin/python src/stoch.py --seed $s --mode $m > results/STO_${m}_s$s.json 2> results/STO_${m}_s$s.err < /dev/null & done; done; wait
