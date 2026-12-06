#!/bin/bash
cd "$(dirname "$0")/.."
for cfg in "6000 0 0" "20000 0 1" "6000 0.01 0" "6000 0.03 0"; do
  read st cn w <<< "$cfg"
  for s in 1 2 3; do
    OMP_NUM_THREADS=1 ./venv/bin/python src/oracle.py --seed $s --steps $st --ctx_noise $cn --wide $w > results/ORA_st${st}_cn${cn}_w${w}_s$s.json 2> results/ORA_st${st}_cn${cn}_w${w}_s$s.err < /dev/null &
  done
done
wait
