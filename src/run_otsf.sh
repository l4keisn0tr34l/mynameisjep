#!/bin/bash
cd "$(dirname "$0")/.."
for s in 1 2 3; do OMP_NUM_THREADS=1 ./venv/bin/python src/oracle_tsf.py --seed $s > results/OTSF_s$s.json 2> results/OTSF_s$s.err < /dev/null & done; wait
