# Gate 11 · Random switching with 16-step training contexts

## Protocol

S16 uses Gate 8's random switching arm with 16 uniform-flow Euler steps to generate the one-frame replacement context. Each of seeds 1, 2, and 3 uses the same initialization, data, batch size, exposure decisions, noise streams, optimizer, learning-rate schedule and 10,000 updates as Gate 8's S arm. Evaluate each S16 checkpoint with K=3 and K=64 uniform-flow Euler on Gate 8's held-out paths and member noise. The matched baseline is Gate 8's saved flow at the same seed and evaluation K.

Rule 1 requires all three seeds at K=64 to have signed h24 speed deficit in [−5%, +5%], h24 slow-tail fraction at most the matched baseline, and h24 coordinate CRPS at most the matched baseline. Under Brief 11, a pass would support the sampler-mismatch explanation and the Self-Forcing principle. Rule 2 calls for learned, miscalibrated recovery if speed overshoot persists with the finer training sampler. Positive deficit indicates slower motion. The speed tolerance marks overshoot outside the calibration band at deficits below −5%.

## K=3 baseline reconciliation

Both calculations use the original unrounded per-seed measurements on the same three saved flow checkpoints. Each seed contributes 32,768 forecast and 2,048 simulator ball displacements at h24. The signed pooled deficit is 100 × (1 − pooled forecast mean speed / pooled simulator mean speed). The pooled simulator mean speed is 0.0344710444.

| K=3 sampler | Model evaluation τ values → terminal τ | Forecast h24 mean speed, seeds 1 / 2 / 3 | Pooled forecast mean speed | Signed pooled deficit |
| --- | --- | --- | ---: | ---: |
| Gate 6, DIAMOND/Karras, churn off | 0.166667, 0.779373, 0.998004 → 1 | 0.0212761277 / 0.0254256081 / 0.0227263575 | 0.0231426978 | +32.86% |
| Gate 8, uniform flow Euler | 0, 1/3, 2/3 → 1 | 0.0190822443 / 0.0203836622 / 0.0201244657 | 0.0198634574 | +42.38% |

Gate 6 uses the DIAMOND/Karras σ ladder (σ_max = 5, σ_min = 0.002, ρ = 7, then σ = 0) and maps it to τ = 1/(1 + σ). Its initial unit Gaussian in additive-noise coordinates reaches the flow model as noise/6 at τ = 1/6. Gate 8 starts with unit Gaussian at τ = 0 and takes uniform steps in τ. The measurements compare those two sampler configurations, which differ in both grid and initial flow state. Gate 6 source records are in [run6.log](run6.log). Gate 8 used the original flow evaluation JSON records from the run recorded in [run8.log](run8.log).

Suggested README wording

> “At K=3 on the same flow checkpoints, the signed pooled h24 speed deficit was **+32.86% with the DIAMOND/Karras τ grid (churn off)** and **+42.38% with the uniform flow τ grid**.”

Gate 8 originally averaged the three per-seed ratios. The signed pooled calculation rounds to the same value.

## Training

All jobs ran on CPU with one PyTorch thread per process. A forward-hook check verified the sampler uses every uniform τ point for K=3, 16, and 64 and stops gradients through generated contexts. The generated-context update counts match the saved Gate 8 S checkpoints seed by seed.

| Seed | Teacher-forced updates | Generated-context updates | Total updates | CPU job wall time (s) | Checkpoint |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 5028 | 4972 | 10000 | 78.0 | [`gate11-s16-seed1.pt`](../../ckpt/gate11-s16-seed1.pt) |
| 2 | 4973 | 5027 | 10000 | 78.0 | [`gate11-s16-seed2.pt`](../../ckpt/gate11-s16-seed2.pt) |
| 3 | 4998 | 5002 | 10000 | 78.5 | [`gate11-s16-seed3.pt`](../../ckpt/gate11-s16-seed3.pt) |

## Held-out results

Each seed uses the same 1,024 paths and 16 ensemble members as Gate 8. Tail is the share of ball displacements below 0.02. CRPS is the empirical ensemble coordinate score at h24. The archived baseline is the saved Gate 5 flow at the same seed and evaluation K.

### K=3 uniform flow Euler

| Seed | S16 h8 tail (%) | S16 h16 tail (%) | h24 tail (%), S16 / flow | h24 signed deficit (%), S16 / flow | h24 CRPS, S16 / flow | S16 job wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.10 | 13.53 | 13.09 / 50.12 | -1.18 / +44.46 | 0.15199 / 0.14626 | 5.9 |
| 2 | 17.10 | 19.03 | 18.74 / 46.64 | +4.74 / +40.91 | 0.15405 / 0.14244 | 5.9 |
| 3 | 15.19 | 16.07 | 15.72 / 48.82 | +5.59 / +41.77 | 0.15482 / 0.14189 | 5.8 |

S16 lowered the h24 slow tail and the absolute h24 speed deficit on all three seeds at K=3. Its h24 CRPS increased on all three.

### K=64 uniform flow Euler

| Seed | S16 h8 tail (%) | S16 h16 tail (%) | h24 tail (%), S16 / flow | h24 signed deficit (%), S16 / flow | h24 CRPS, S16 / flow | S16 job wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.94 | 3.94 | 2.68 / 23.51 | -8,960.58 / +14.18 | 0.31971 / 0.13459 | 96.9 |
| 2 | 8.15 | 6.03 | 4.06 / 23.58 | -410,839.38 / +11.64 | 17.69767 / 0.13237 | 97.7 |
| 3 | 5.97 | 4.22 | 2.82 / 19.61 | -5,808.66 / +4.36 | 0.27056 / 0.13119 | 97.8 |

## Pre-registered outcome

**Rule 1 failed on all three seeds. Rule 2 was met on all three seeds.** At K=64 the h24 slow tail was below the matched baseline on 3/3 seeds, the signed deficit was within ±5% on 0/3, and CRPS was at most baseline on 0/3. The mean speeds for seeds 1–3 were 3.11279, 141.75408, and 2.04219 against simulator means of approximately 0.0344. Overshoot persisted with the finer training sampler, consistent with learned, miscalibrated recovery under Brief 11's rule. The experiment still leaves a 16-to-64 step gap between training and inference.

The archived and new evaluations agree exactly on the simulator speed and tail summaries and the eligible true-context counts within each seed. The saved baseline and original switching checkpoint hashes matched their pre-run values. Every S16 training and evaluation process completed in under 100 seconds of reported job time.

## Reproduce

Run from the repository root with the three Gate 5 checkpoints available. Training requires unused S16 checkpoint names. Each command emits JSON lines.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
for seed in 1 2 3; do
  timeout 570s venv/bin/python -B -u src/codex_gate8.py --train S16 --seed "$seed"
done
for k in 3 64; do
  for seed in 1 2 3; do
    timeout 570s venv/bin/python -B -u src/codex_gate8.py --evaluate S16 --seed "$seed" --k "$k"
  done
done
```
