#!/bin/bash
cd "$(dirname "$0")/.."
for s in 1 2 3; do OMP_NUM_THREADS=1 ./venv/bin/python src/oracle.py --seed $s --steps 6000 > results/ORC_s$s.json 2> results/ORC_s$s.err < /dev/null & done; wait
