# Brief 14 — Inference-time clamp and renderer projection

## Protocol

Evaluate the saved Gate 12 width-8 flow baselines and Gate 13b FL checkpoints for seeds 2 and 3. Use 1,024 paths with 16 members each, two real encoder frames as the initial context, depths K=3 and K=64, and horizons h8, h16, and h24. Reuse the Gate 13b held-out simulator paths, paired Gaussian noise, frozen encoder, render grid, and 40,000-latent real reference bank.

- **As-is** uses the `Flow.sample` output directly.
- **Clamp** applies `3 * tanh(z / 3)` once to the complete next-frame latent returned by `Flow.sample` at every forecast step, including the terminal frame.
- **Oracle** inverts each generated ball latent on the render grid, renders and re-encodes the assigned positions, and uses that latent for the next context. Grid assignments cover [0, 1]² at 0.0025 spacing.

Measure the state after each arm's intervention. At h24, compute marginal empirical CRPS over the 16 grid-decoded positions per ball coordinate against the exact simulator positions. Average over paths, balls, and coordinates. At each measured horizon, compute mean decoded speed from the previous frame, the fraction with speed below 0.02 per frame, the fraction of decoded balls outside [0.05, 0.95]², the signed component fraction `z > 3`, and the absolute fraction `|z| > 3`. The 1-NN ratio is mean rollout distance divided by the matched real mean and serves as a descriptive diagnostic, especially for the oracle.

Assess the clamp ordering within each checkpoint family. The gate requires its h24 K=64 ratio to be at most its h24 K=3 ratio on both seeds. For each family, the oracle gate requires an h24 CRPS reduction of at least 10% versus clamp on both seeds at both K values. If the oracle does not help, the brief treats drift as a symptom and stops method work.

Run from the repository root with `venv_gpu/bin/python -B src/codex_gate14.py --seed SEED --weights WEIGHTS --device cuda` for `SEED` in `2 3` and `WEIGHTS` in `baseline fl`.

## Rollout measurements

Each row has 32,768 decoded ball positions and speeds and 262,144 latent components. A dash denotes a horizon where the protocol omits CRPS. The simulator speed reference uses 2,048 displacements per horizon.

### Baseline, seed 2

- h8 simulator mean speed 0.034516, slow tail 1.42% (29/2048), real mean 1-NN 0.835655.
- h16 simulator mean speed 0.034617, slow tail 1.32% (27/2048), real mean 1-NN 0.825907.
- h24 simulator mean speed 0.034495, slow tail 1.81% (37/2048), real mean 1-NN 0.810878.

| K | Arm | Horizon | Position CRPS | Mean speed | Slow tail | Outside walls | z > 3 | Magnitude > 3 | 1-NN ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | as-is | h8 | — | 0.067894 | 35.76% | 14.38% | 0.10% | 0.14% | 2.386 |
| 3 | as-is | h16 | — | 0.090525 | 58.88% | 18.44% | 0.20% | 0.27% | 2.953 |
| 3 | as-is | h24 | 0.170346 | 0.087713 | 66.15% | 17.56% | 0.24% | 0.32% | 3.092 |
| 3 | clamp | h8 | — | 0.148187 | 61.95% | 52.22% | 0.00% | 0.00% | 2.896 |
| 3 | clamp | h16 | — | 0.140401 | 70.50% | 42.78% | 0.00% | 0.00% | 3.080 |
| 3 | clamp | h24 | 0.215682 | 0.127844 | 75.74% | 40.46% | 0.00% | 0.00% | 3.249 |
| 3 | oracle | h8 | — | 0.020580 | 46.80% | 13.96% | 0.00% | 0.00% | 1.013 |
| 3 | oracle | h16 | — | 0.016018 | 68.27% | 14.55% | 0.00% | 0.00% | 1.030 |
| 3 | oracle | h24 | 0.186423 | 0.013991 | 77.72% | 14.25% | 0.00% | 0.00% | 1.057 |
| 64 | as-is | h8 | — | 0.066473 | 21.59% | 18.05% | 0.63% | 1.14% | 2.537 |
| 64 | as-is | h16 | — | 0.094141 | 41.64% | 21.41% | 3.24% | 5.86% | 4.459 |
| 64 | as-is | h24 | 0.190023 | 0.107026 | 45.52% | 19.39% | 8.56% | 15.97% | 9.767 |
| 64 | clamp | h8 | — | 0.145891 | 53.91% | 50.84% | 0.00% | 0.00% | 2.825 |
| 64 | clamp | h16 | — | 0.133131 | 70.25% | 43.94% | 0.00% | 0.00% | 3.070 |
| 64 | clamp | h24 | 0.277574 | 0.104200 | 82.61% | 48.94% | 0.00% | 0.00% | 3.334 |
| 64 | oracle | h8 | — | 0.028947 | 23.68% | 18.30% | 0.00% | 0.00% | 1.006 |
| 64 | oracle | h16 | — | 0.024897 | 36.62% | 26.56% | 0.00% | 0.00% | 1.049 |
| 64 | oracle | h24 | 0.201768 | 0.022110 | 45.60% | 31.28% | 0.00% | 0.00% | 1.088 |

### Baseline, seed 3

- h8 simulator mean speed 0.034545, slow tail 1.46% (30/2048), real mean 1-NN 0.760868.
- h16 simulator mean speed 0.034655, slow tail 0.93% (19/2048), real mean 1-NN 0.780433.
- h24 simulator mean speed 0.034563, slow tail 1.66% (34/2048), real mean 1-NN 0.782147.

| K | Arm | Horizon | Position CRPS | Mean speed | Slow tail | Outside walls | z > 3 | Magnitude > 3 | 1-NN ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | as-is | h8 | — | 0.043679 | 37.61% | 11.62% | 0.07% | 0.16% | 2.486 |
| 3 | as-is | h16 | — | 0.072810 | 58.98% | 17.12% | 0.16% | 0.35% | 3.165 |
| 3 | as-is | h24 | 0.166663 | 0.073928 | 66.04% | 15.39% | 0.22% | 0.52% | 3.312 |
| 3 | clamp | h8 | — | 0.154877 | 58.40% | 58.48% | 0.00% | 0.00% | 3.492 |
| 3 | clamp | h16 | — | 0.120104 | 73.02% | 50.48% | 0.00% | 0.00% | 3.488 |
| 3 | clamp | h24 | 0.210719 | 0.108674 | 74.73% | 40.97% | 0.00% | 0.00% | 3.593 |
| 3 | oracle | h8 | — | 0.021304 | 44.28% | 10.89% | 0.00% | 0.00% | 1.056 |
| 3 | oracle | h16 | — | 0.016248 | 67.71% | 11.39% | 0.00% | 0.00% | 1.034 |
| 3 | oracle | h24 | 0.174941 | 0.014185 | 76.96% | 10.95% | 0.00% | 0.00% | 1.039 |
| 64 | as-is | h8 | — | 0.049775 | 21.89% | 15.19% | 0.42% | 0.93% | 2.614 |
| 64 | as-is | h16 | — | 0.088240 | 39.15% | 23.14% | 3.32% | 6.31% | 4.757 |
| 64 | as-is | h24 | 0.184426 | 0.098414 | 44.52% | 22.69% | 10.36% | 18.33% | 11.917 |
| 64 | clamp | h8 | — | 0.141530 | 52.51% | 57.72% | 0.00% | 0.00% | 3.353 |
| 64 | clamp | h16 | — | 0.100382 | 73.48% | 48.90% | 0.00% | 0.00% | 3.405 |
| 64 | clamp | h24 | 0.262944 | 0.075043 | 81.90% | 40.13% | 0.00% | 0.00% | 3.522 |
| 64 | oracle | h8 | — | 0.030902 | 20.76% | 12.30% | 0.00% | 0.00% | 1.039 |
| 64 | oracle | h16 | — | 0.027435 | 30.64% | 17.95% | 0.00% | 0.00% | 1.022 |
| 64 | oracle | h24 | 0.186812 | 0.025567 | 36.80% | 20.29% | 0.00% | 0.00% | 1.039 |

### FL, seed 2

- h8 simulator mean speed 0.034516, slow tail 1.42% (29/2048), real mean 1-NN 0.835655.
- h16 simulator mean speed 0.034617, slow tail 1.32% (27/2048), real mean 1-NN 0.825907.
- h24 simulator mean speed 0.034495, slow tail 1.81% (37/2048), real mean 1-NN 0.810878.

| K | Arm | Horizon | Position CRPS | Mean speed | Slow tail | Outside walls | z > 3 | Magnitude > 3 | 1-NN ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | as-is | h8 | — | 0.065833 | 32.47% | 13.99% | 0.10% | 0.15% | 2.334 |
| 3 | as-is | h16 | — | 0.086805 | 56.09% | 17.31% | 0.22% | 0.31% | 2.924 |
| 3 | as-is | h24 | 0.167292 | 0.086921 | 63.69% | 15.73% | 0.29% | 0.40% | 3.086 |
| 3 | clamp | h8 | — | 0.149772 | 60.79% | 52.24% | 0.00% | 0.00% | 2.897 |
| 3 | clamp | h16 | — | 0.142181 | 69.11% | 40.58% | 0.00% | 0.00% | 3.083 |
| 3 | clamp | h24 | 0.210928 | 0.126802 | 75.90% | 37.34% | 0.00% | 0.00% | 3.253 |
| 3 | oracle | h8 | — | 0.021816 | 41.49% | 14.59% | 0.00% | 0.00% | 1.012 |
| 3 | oracle | h16 | — | 0.017309 | 62.02% | 15.72% | 0.00% | 0.00% | 1.033 |
| 3 | oracle | h24 | 0.183065 | 0.015256 | 71.53% | 15.70% | 0.00% | 0.00% | 1.058 |
| 64 | as-is | h8 | — | 0.064105 | 19.74% | 16.94% | 0.55% | 1.03% | 2.442 |
| 64 | as-is | h16 | — | 0.095350 | 38.74% | 19.96% | 2.87% | 5.37% | 4.102 |
| 64 | as-is | h24 | 0.188303 | 0.105930 | 42.65% | 17.90% | 7.66% | 14.38% | 8.065 |
| 64 | clamp | h8 | — | 0.145388 | 53.51% | 50.47% | 0.00% | 0.00% | 2.815 |
| 64 | clamp | h16 | — | 0.136682 | 67.97% | 42.07% | 0.00% | 0.00% | 3.075 |
| 64 | clamp | h24 | 0.277310 | 0.105248 | 81.48% | 44.78% | 0.00% | 0.00% | 3.345 |
| 64 | oracle | h8 | — | 0.029691 | 21.66% | 18.25% | 0.00% | 0.00% | 1.005 |
| 64 | oracle | h16 | — | 0.026141 | 32.23% | 26.66% | 0.00% | 0.00% | 1.046 |
| 64 | oracle | h24 | 0.202101 | 0.023627 | 40.49% | 31.53% | 0.00% | 0.00% | 1.084 |

### FL, seed 3

- h8 simulator mean speed 0.034545, slow tail 1.46% (30/2048), real mean 1-NN 0.760868.
- h16 simulator mean speed 0.034655, slow tail 0.93% (19/2048), real mean 1-NN 0.780433.
- h24 simulator mean speed 0.034563, slow tail 1.66% (34/2048), real mean 1-NN 0.782147.

| K | Arm | Horizon | Position CRPS | Mean speed | Slow tail | Outside walls | z > 3 | Magnitude > 3 | 1-NN ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | as-is | h8 | — | 0.041664 | 34.73% | 11.67% | 0.08% | 0.16% | 2.416 |
| 3 | as-is | h16 | — | 0.070140 | 55.87% | 16.33% | 0.18% | 0.40% | 3.122 |
| 3 | as-is | h24 | 0.166111 | 0.067278 | 63.94% | 14.37% | 0.25% | 0.56% | 3.285 |
| 3 | clamp | h8 | — | 0.153809 | 56.65% | 56.51% | 0.00% | 0.00% | 3.475 |
| 3 | clamp | h16 | — | 0.112987 | 72.54% | 47.68% | 0.00% | 0.00% | 3.462 |
| 3 | clamp | h24 | 0.208269 | 0.103862 | 74.20% | 37.54% | 0.00% | 0.00% | 3.578 |
| 3 | oracle | h8 | — | 0.022579 | 38.71% | 11.29% | 0.00% | 0.00% | 1.051 |
| 3 | oracle | h16 | — | 0.017632 | 60.74% | 12.30% | 0.00% | 0.00% | 1.035 |
| 3 | oracle | h24 | 0.171385 | 0.015511 | 70.74% | 12.13% | 0.00% | 0.00% | 1.041 |
| 64 | as-is | h8 | — | 0.045589 | 20.66% | 14.06% | 0.40% | 0.81% | 2.518 |
| 64 | as-is | h16 | — | 0.084398 | 36.73% | 21.72% | 2.96% | 5.53% | 4.471 |
| 64 | as-is | h24 | 0.184906 | 0.100930 | 42.99% | 21.84% | 9.30% | 16.50% | 10.377 |
| 64 | clamp | h8 | — | 0.143761 | 51.74% | 56.96% | 0.00% | 0.00% | 3.336 |
| 64 | clamp | h16 | — | 0.093033 | 75.90% | 50.06% | 0.00% | 0.00% | 3.397 |
| 64 | clamp | h24 | 0.274296 | 0.072546 | 83.95% | 39.42% | 0.00% | 0.00% | 3.544 |
| 64 | oracle | h8 | — | 0.030845 | 19.38% | 11.25% | 0.00% | 0.00% | 1.036 |
| 64 | oracle | h16 | — | 0.027586 | 28.45% | 16.12% | 0.00% | 0.00% | 1.023 |
| 64 | oracle | h24 | 0.185698 | 0.025846 | 33.64% | 17.79% | 0.00% | 0.00% | 1.038 |

## Preregistered results

**Clamp ordering gate failed for both checkpoint families.** The clamp reduced K=64 h24 drift on every checkpoint and reversed the ordering on seed 3 only. Clamped K=3 h24 drift still ranged from 3.249× to 3.593× the real reference.

| Weights | Seed | As-is K=3 ratio | As-is K=64 ratio | Clamp K=3 ratio | Clamp K=64 ratio | K=64 ≤ K=3 with clamp |
|---|---:|---:|---:|---:|---:|---|
| baseline | 2 | 3.092 | 9.767 | 3.249 | 3.334 | No |
| baseline | 3 | 3.312 | 11.917 | 3.593 | 3.522 | Yes |
| fl | 2 | 3.086 | 8.065 | 3.253 | 3.345 | No |
| fl | 3 | 3.285 | 10.377 | 3.578 | 3.544 | Yes |

**Oracle CRPS gate passed in all eight comparisons.** Projection improved h24 decoded-position CRPS by 13.2–32.3% versus clamp. Under the preregistered comparison this supports a causal contribution from off-support drift and justifies evaluating a learned projection. The as-is arm had the lowest h24 CRPS in all eight matched comparisons, so the supported benefit is specific to the clamp comparison. The oracle 1-NN ratios describe the rendered and re-encoded states.

| Weights | Seed | K | As-is h24 CRPS | Clamp h24 CRPS | Oracle h24 CRPS | Oracle reduction vs. clamp |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 3 | 0.170346 | 0.215682 | 0.186423 | 13.57% |
| baseline | 2 | 64 | 0.190023 | 0.277574 | 0.201768 | 27.31% |
| baseline | 3 | 3 | 0.166663 | 0.210719 | 0.174941 | 16.98% |
| baseline | 3 | 64 | 0.184426 | 0.262944 | 0.186812 | 28.95% |
| fl | 2 | 3 | 0.167292 | 0.210928 | 0.183065 | 13.21% |
| fl | 2 | 64 | 0.188303 | 0.277310 | 0.202101 | 27.12% |
| fl | 3 | 3 | 0.166111 | 0.208269 | 0.171385 | 17.71% |
| fl | 3 | 64 | 0.184906 | 0.274296 | 0.185698 | 32.30% |

## Verification

All 72 rollout rows and 24 h24 CRPS values were present. The as-is arm reproduced all 24 published drift ratios to three decimals. Within each seed, the same real reference, simulator speed, and slow-tail counts were recovered for both checkpoint families. The clean grid-inversion coordinate RMSE was below 0.001 for both seeds, and the simulator slow counts matched a direct calculation from the held-out simulator frames. The evaluation used CUDA and the saved checkpoints in inference mode.
