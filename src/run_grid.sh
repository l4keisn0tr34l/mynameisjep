#!/bin/bash
# usage: run_grid.sh SEED STEPS
S=$1; N=$2; PY=./venv/bin/python
run(){ name=$1; shift; OMP_NUM_THREADS=1 $PY src/testbed.py --seed $S --steps $N --name $name "$@" > results/${name}_s$S.json 2>/dev/null; }
run A_det --mode det &
run A_det_sw --mode det --switch 0.5 &
run B_diff_sw --mode diff --switch 0.5 &
run C_short_cn --mode short --cn 0.2 --cn_eval 0.1 &
wait
run C_short_plain --mode short &
run B_diff_plain --mode diff &
run C_diff_cn --mode diff --cn 0.2 --cn_eval 0.1 &
run A_det_cn --mode det --cn 0.2 --cn_eval 0.1 &
wait
