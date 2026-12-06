#!/bin/bash
cd "$(dirname "$0")/.."
for p in first second; do for s in 1 2 3; do
  OMP_NUM_THREADS=1 ./venv/bin/python src/oracle.py --seed $s --steps 6000 --param $p > results/ORB_${p}_s$s.json 2> results/ORB_${p}_s$s.err < /dev/null &
done; done; wait
