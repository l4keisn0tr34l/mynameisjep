# Gate 2 · few-step speed contraction

Gate 1 passed on seed 1 before the three Gate 2 jobs started. Seed 1 reuses that checkpoint and the other two seeds train the same configuration and must independently pass the same one-step checks before rolling out. Each seed uses 1,024 held-out paths and 16 ensemble members. Offsets sample the same 38 starting indices as Gate 1 and leave enough true frames for 24 predictions. The arms share evaluation paths and noise draws within each seed. Each arm starts from two true frames and feeds back its own predictions through h24.

The primary comparison uses the arithmetic mean across seeds of the relative h1 deficit, `100 × (1 − sample speed / true speed)`. Gate 2 supports the proposed mechanism if a positive deficit at K=1 decreases monotonically across K = 1, 2, 4, 8, 16, 64. The comparison uses unrounded values. Individual-seed results show whether the pattern replicates. CRPS is the empirical scalar score averaged over the four position coordinates and paths. The evaluator checks it against the pairwise formula and a known numerical example.

The K=4 shortcut-forcing comparator uses the same network, training paths, displacement scales, and optimizer budget. Three quarters of each batch use direct x-prediction at a marked step size of 1/64. The remainder uses a dyadic shortcut of 1/32, 1/16, 1/8, or 1/4 and learns to match two stop-gradient half-steps. The comparator uses the same four Euler update locations as plain K=4, with its shortcut step size supplied to the network.

```sh
for seed in 1 2 3; do
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
    timeout 590s venv/bin/python -u src/codex_stoch_rollout.py --seed "$seed" \
    --validated /tmp/jepresearch-brief3-gate1.pt &
done
wait
```

## Per-seed Gate 1 confirmation

| Seed | Speed (sample / true) | Turn rate (sample / true) | Spread (sample / true bounds) | Gate 1 |
|---:|---:|---:|---:|---|
| 1 | 0.034367 / 0.034440 | 8.705% / 9.428% | 0.010784 / [0.011039, 0.011698] | Pass |
| 2 | 0.034461 / 0.034524 | 8.974% / 9.436% | 0.011077 / [0.011061, 0.011744] | Pass |
| 3 | 0.034590 / 0.034517 | 9.003% / 9.760% | 0.011098 / [0.011051, 0.011790] | Pass |

## Realized reference speed

| Seed | h1 | h16 | h24 |
|---:|---:|---:|---:|
| 1 | 0.034171 | 0.034310 | 0.034355 |
| 2 | 0.034444 | 0.034617 | 0.034495 |
| 3 | 0.034563 | 0.034655 | 0.034563 |

## Per-seed rollouts

| Seed | Sampler | K | Speed h1 | Speed h16 | Speed h24 | h1 deficit (%) | CRPS h1 | CRPS h16 | CRPS h24 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Flow | 1 | 0.032417 | 0.012352 | 0.005289 | 5.134261 | 0.002505 | 0.145345 | 0.215864 |
| 1 | Flow | 2 | 0.033047 | 0.017261 | 0.011196 | 3.289947 | 0.001766 | 0.113133 | 0.168755 |
| 1 | Flow | 4 | 0.033699 | 0.024761 | 0.020946 | 1.381052 | 0.001652 | 0.099253 | 0.142180 |
| 1 | Flow | 8 | 0.033900 | 0.028676 | 0.026625 | 0.793924 | 0.001661 | 0.095587 | 0.135285 |
| 1 | Flow | 16 | 0.034090 | 0.031388 | 0.030367 | 0.238564 | 0.001681 | 0.094312 | 0.132776 |
| 1 | Flow | 64 | 0.034131 | 0.031096 | 0.029482 | 0.119135 | 0.001721 | 0.095861 | 0.134589 |
| 1 | Shortcut | 4 | 0.033850 | 0.027785 | 0.025509 | 0.939659 | 0.001696 | 0.096068 | 0.136010 |
| 2 | Flow | 1 | 0.032757 | 0.013664 | 0.006927 | 4.895836 | 0.002440 | 0.146833 | 0.213763 |
| 2 | Flow | 2 | 0.033356 | 0.017159 | 0.010918 | 3.159333 | 0.001715 | 0.114465 | 0.168768 |
| 2 | Flow | 4 | 0.034070 | 0.026236 | 0.022738 | 1.085666 | 0.001598 | 0.098341 | 0.138951 |
| 2 | Flow | 8 | 0.034176 | 0.028626 | 0.026415 | 0.778558 | 0.001619 | 0.095722 | 0.134447 |
| 2 | Flow | 16 | 0.034318 | 0.031199 | 0.029662 | 0.364614 | 0.001627 | 0.092895 | 0.130860 |
| 2 | Flow | 64 | 0.034436 | 0.032203 | 0.030480 | 0.021891 | 0.001671 | 0.094017 | 0.132373 |
| 2 | Shortcut | 4 | 0.034122 | 0.027868 | 0.025291 | 0.934692 | 0.001653 | 0.096496 | 0.135228 |
| 3 | Flow | 1 | 0.032929 | 0.014557 | 0.008413 | 4.727362 | 0.002469 | 0.140967 | 0.209418 |
| 3 | Flow | 2 | 0.033411 | 0.016497 | 0.010262 | 3.332490 | 0.001795 | 0.112739 | 0.170156 |
| 3 | Flow | 4 | 0.034227 | 0.026548 | 0.023211 | 0.972194 | 0.001651 | 0.094400 | 0.136687 |
| 3 | Flow | 8 | 0.034322 | 0.028554 | 0.026633 | 0.698169 | 0.001662 | 0.093277 | 0.133988 |
| 3 | Flow | 16 | 0.034495 | 0.031638 | 0.030792 | 0.196390 | 0.001674 | 0.091566 | 0.130939 |
| 3 | Flow | 64 | 0.034660 | 0.033900 | 0.033054 | -0.280179 | 0.001728 | 0.092284 | 0.131191 |
| 3 | Shortcut | 4 | 0.034385 | 0.028859 | 0.026645 | 0.515467 | 0.001698 | 0.092798 | 0.132161 |

## Three-seed means

| Sampler | K | Speed h1 | Speed h16 | Speed h24 | h1 deficit (%) | CRPS h1 | CRPS h16 | CRPS h24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flow | 1 | 0.032701 | 0.013525 | 0.006877 | 4.919153 | 0.002471 | 0.144381 | 0.213015 |
| Flow | 2 | 0.033271 | 0.016972 | 0.010792 | 3.260590 | 0.001758 | 0.113446 | 0.169226 |
| Flow | 4 | 0.033999 | 0.025848 | 0.022298 | 1.146304 | 0.001634 | 0.097331 | 0.139273 |
| Flow | 8 | 0.034133 | 0.028619 | 0.026558 | 0.756884 | 0.001648 | 0.094862 | 0.134573 |
| Flow | 16 | 0.034301 | 0.031408 | 0.030273 | 0.266523 | 0.001660 | 0.092924 | 0.131525 |
| Flow | 64 | 0.034409 | 0.032400 | 0.031005 | -0.046385 | 0.001707 | 0.094054 | 0.132718 |
| Shortcut | 4 | 0.034119 | 0.028171 | 0.025815 | 0.796606 | 0.001682 | 0.095120 | 0.134466 |

Mean realized reference speeds at h1, h16, and h24 were 0.034393, 0.034528, 0.034471.

## Gate decision

**PASS. The results support few-step sampling bias as a mechanism for speed contraction in this testbed.** The mean signed h1 deficit at K = 1, 2, 4, 8, 16, 64 was 4.919%, 3.261%, 1.146%, 0.757%, 0.267%, -0.046%. The signed deficit decreased at every K increment on 3 of 3 seeds. Seed 3 overshot true h1 speed by 0.280% at K=64.

At K=4, shortcut forcing reduced the mean h1 speed deficit from 1.146% to 0.797%. At h24 it raised mean speed from 0.022298 to 0.025815 and lowered mean CRPS from 0.139273 to 0.134466. The K=64 arm retained a residual h24 speed deficit of 10.06% and had higher h24 CRPS than K=16 (0.132718 versus 0.131525).
