# Brief 5 · Wall contact and exposure

## Design

This CPU analysis reuses Gate 2's plain flow, held-out paths, offsets and initial Gaussian streams. Each seed has 1,024 two-ball paths and 16 ensemble members. Seed 1 uses the saved Gate 1 checkpoint. The earlier Gate 2 runner trained seeds 2 and 3 in memory and saved neither. No other copies were found in the workspace or among the prior run checkpoints. The missing models use the saved seed-1 update count and the unchanged plain-flow training function. All three checkpoints are retained in the ignored `ckpt/` directory.

The decision follows the brief's preregistered rules. Concentration among bounced balls and post-clip contexts supports a clipping artifact. A deficit on never-contact balls together with a larger one-step deficit from matched self-generated contexts supports exposure bias. Other outcomes are inconclusive.

A horizon's speed is the length of the displacement at its final step, as in Gate 2. The primary contact label is per realized simulator ball and checks the endpoints of forecast steps 1 through h for a wall within 10⁻⁶. Its model speed averages the 16 member displacements for that ball. The stricter sensitivity cohort keeps individual ball-member pairs with no simulator contact and no generated wall reach or crossing through h, including the initial context's final position. That cohort depends on the generated path and can favor slower members. The simulator remains clipped and the flow feeds its raw generated positions back as in Gate 2.

Teacher forcing uses the two initial true frames and the simulator's conditional next-speed mean given the recorded heading and physical speed. The oracle integrates uniform kicks on a 256-angle grid and clips proposed positions. A context ending on a wall is post-clip. Among the others, a context is wall-adjacent if a move at its physical speed could reach a wall and interior otherwise.

After k = 1, 8, 15 and 23 generated steps at K=64, each ball's free context is matched to a true context at the same lead, seed and ball index. Match with replacement to the closest true context in squared distance after scaling by the two calipers: 0.001 in last observed displacement speed and 0.005 in nearest-wall distance. Match only on common support, preserving boundary and guaranteed-interior status (clearance greater than 0.05 + 10⁻⁶). Positions outside the box by more than 10⁻⁶ are unmatched. The paired one-step samples share the free run's Gaussian draw and both use the matched true context's expected next speed as their reference. Deficit is 100 × (1 − mean sampled speed / mean reference speed). The interior exposure cohort also requires no generated wall reach or crossing through k. In that cohort we also divide each one-step output speed by its own context's incoming speed and compare the resulting ratios. This checks sensitivity to the speed differences allowed by the matching caliper.

```sh
for seed in 1 2 3; do
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
    timeout 590s venv/bin/python -u src/codex_gate5.py --prepare --seed "$seed"
  for k in 4 64; do
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
      timeout 590s venv/bin/python -u src/codex_gate5.py --seed "$seed" --steps "$k"
  done
done
```

## Teacher-forced one-step speed at K=64

| True context | Ball contexts | Mean sampled speed | Mean oracle speed | Pooled deficit | Seed 1 / 2 / 3 deficit |
|---|---:|---:|---:|---:|---|
| Interior | 5,101 | 0.034598 | 0.034598 | 0.00% | 0.00% / 0.05% / −0.05% |
| Wall-adjacent | 757 | 0.032443 | 0.032344 | −0.31% | 0.15% / −0.06% / −0.92% |
| Immediately after clip | 286 | 0.036240 | 0.036316 | 0.21% | 0.71% / 0.68% / −0.75% |

## Final-step speed by wall contact

| K | Horizon | All deficit | Simulator contact | Simulator no contact | Neither path contacts wall |
|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 25.14% | 26.02% | 23.49% | 24.77% |
| 4 | 24 | 35.31% | 35.00% | 36.81% | 41.05% |
| 64 | 16 | 6.16% | 5.88% | 6.70% | 7.43% |
| 64 | 24 | 10.05% | 9.48% | 12.84% | 23.01% |

The primary split includes 3,849 contact and 2,295 no-contact simulator balls at h16 and 4,929 contact and 1,215 no-contact balls at h24. The stricter cohort contains 31,776 and 16,144 ball-member pairs at K=4 and 26,805 and 12,056 at K=64, respectively. Pooled rows use the ratio of summed speeds.

| Seed | K | Horizon | All sampled / true speed | Contact deficit (balls) | No-contact deficit (balls) | Neither path deficit (pairs) |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 4 | 16 | 0.024761 / 0.034310 | 27.97% (1,301) | 27.57% (747) | 28.88% (10,470) |
| 1 | 4 | 24 | 0.020946 / 0.034355 | 38.42% (1,655) | 42.07% (393) | 46.10% (5,328) |
| 2 | 4 | 16 | 0.026236 / 0.034617 | 25.26% (1,277) | 22.29% (771) | 23.50% (10,657) |
| 2 | 4 | 24 | 0.022738 / 0.034495 | 33.85% (1,658) | 35.28% (390) | 39.38% (5,152) |
| 3 | 4 | 16 | 0.026548 / 0.034655 | 24.83% (1,271) | 20.70% (777) | 21.94% (10,649) |
| 3 | 4 | 24 | 0.023211 / 0.034563 | 32.74% (1,616) | 33.33% (432) | 37.68% (5,664) |
| 1 | 64 | 16 | 0.031096 / 0.034310 | 10.00% (1,301) | 8.15% (747) | 7.77% (8,935) |
| 1 | 64 | 24 | 0.029482 / 0.034355 | 14.30% (1,655) | 13.59% (393) | 20.36% (4,042) |
| 2 | 64 | 16 | 0.032203 / 0.034617 | 6.46% (1,277) | 7.91% (771) | 8.55% (8,940) |
| 2 | 64 | 24 | 0.030480 / 0.034495 | 10.78% (1,658) | 16.06% (390) | 27.26% (3,868) |
| 3 | 64 | 16 | 0.033900 / 0.034655 | 1.18% (1,271) | 4.05% (777) | 5.93% (8,930) |
| 3 | 64 | 24 | 0.033054 / 0.034563 | 3.30% (1,616) | 9.22% (432) | 21.76% (4,146) |

The all-ball speeds for each seed, K and horizon agree with the published Gate 2 values at their reported precision.

## Matched one-step exposure test at K=64

| Generated steps k | Cohort | Matched / eligible | Free deficit | True deficit | Free minus true (pp) | Mean absolute speed gap | Mean absolute wall-distance gap |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | All | 90,741 / 98,304 | −0.494% | −0.011% | −0.484 | 0.000179 | 0.000455 |
| 1 | Interior, no generated contact | 74,760 / 76,606 | −0.121% | −0.023% | −0.097 | 0.000164 | 0.000363 |
| 8 | All | 65,337 / 98,304 | −0.459% | −0.032% | −0.427 | 0.000391 | 0.001901 |
| 8 | Interior, no generated contact | 37,374 / 54,707 | −0.084% | −0.015% | −0.069 | 0.000403 | 0.001951 |
| 15 | All | 58,085 / 98,304 | −0.144% | −0.119% | −0.026 | 0.000394 | 0.001947 |
| 15 | Interior, no generated contact | 22,565 / 38,770 | 0.021% | 0.025% | −0.004 | 0.000407 | 0.002015 |
| 23 | All | 55,287 / 98,304 | −0.190% | −0.145% | −0.045 | 0.000392 | 0.001949 |
| 23 | Interior, no generated contact | 13,534 / 27,627 | 0.114% | 0.048% | 0.066 | 0.000402 | 0.001998 |

| Generated steps k | All, gap for seeds 1 / 2 / 3 (pp) | No-contact interior, gap for seeds 1 / 2 / 3 (pp) |
|---:|---|---|
| 1 | −0.396 / −0.554 / −0.501 | −0.146 / −0.091 / −0.055 |
| 8 | −0.287 / −0.602 / −0.383 | 0.033 / −0.171 / −0.067 |
| 15 | −0.007 / −0.204 / 0.137 | −0.045 / −0.025 / 0.062 |
| 23 | 0.264 / −0.393 / −0.010 | 0.135 / 0.064 / −0.028 |

The interior sensitivity check reproduced the original metrics exactly. The table gives the free-minus-true deficit gap after dividing each output speed by its own incoming speed. At k=23, the mean incoming speed difference (free minus true) was -8.05e-8 over all pairs and -1.02e-5 in the no-contact interior.

| Generated steps k | Pooled gap (pp) | Seed 1 / 2 / 3 gap (pp) |
|---:|---:|---|
| 1 | 0.010 | 0.009 / 0.005 / 0.018 |
| 8 | −0.020 | 0.016 / −0.060 / −0.018 |
| 15 | −0.003 | −0.057 / 0.007 / 0.045 |
| 23 | 0.033 | 0.092 / 0.033 / −0.050 |

## Decision

**Inconclusive under the preregistered rules.** At K=64 and h24, the deficit was 12.84% for balls that never contacted a wall in the simulator and 9.48% for balls that did. The teacher-forced deficit immediately after a clip was 0.21% pooled, with differing signs across seeds. The residual did not concentrate in the wall-contact cohorts as rule (a) predicts.

For rule (b), the pooled matched comparison across all matched pairs showed smaller deficits from generated contexts at all four leads. In the no-contact interior at k=23, generated contexts had a 0.066 percentage-point larger deficit using the shared reference and a 0.033-point larger deficit after accounting for incoming speed. Both gaps changed sign across seeds. The k=23 probes matched 56% of all generated ball contexts and 49% of the no-contact interior contexts, leaving the rest outside this comparison.
