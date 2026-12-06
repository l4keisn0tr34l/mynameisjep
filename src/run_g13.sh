#!/bin/bash
cd "$(dirname "$0")"
run(){ n=$1; shift; for s in 1 2 3; do OMP_NUM_THREADS=1 ../venv/bin/python gate13.py --seed $s --name $n "$@" > ../results/g13/${n}_s$s.log 2>&1 & done; }
run SC --updates 3000 --lam_es 1 --lam_tail 5
run ES --updates 3000 --lam_es 1 --lam_tail 0
run TL --updates 3000 --lam_es 0 --lam_tail 5
run SCL --updates 10000 --lam_es 1 --lam_tail 5
run SCH --updates 3000 --lam_es 1 --lam_tail 20
wait
