# Experiment 8 — Target noise and replica averaging

**H* is unsupported as a general account of free-run error growth in this testbed.**

## Design

This experiment uses the bouncing-ball simulator, learned 16-dimensional `Enc`, and deterministic two-frame predictor from `ctxlen.py`. Every run uses seeds 1, 2, or 3, 3,000 joint encoder/predictor updates, and the baseline optimizer, batch size, clean-latent regularizer, and detached target. Conditions with the same seed use the same simulated training, probe, and evaluation data. The position probe trains for 5,000 updates using 300 clean trajectories of 40 frames each. Evaluation uses 256 separate trajectories. Free runs start with two clean frames and feed back predicted latents for 32 steps. Position errors are per-coordinate RMSE. [Baseline source](../../src/ctxlen.py)

- **A. Controlled target noise.** Add independent Gaussian noise to the detached target on every update, with per-dimension latent SD \(s\) of 0, 0.1, 0.2, or 0.4. Compare the dose response at h8, h16, and h32 and compute h8 divided by clean probe-floor RMSE separately for each seed. Use a descriptive tolerance of ±20% from the clean run's mean ratio for approximate constancy.
- **B. Replica correction.** For each target frame, independently shift each view by a uniformly drawn integer offset in \(\{-1,0,1\}\) on each axis with zero padding, then add independent Gaussian pixel noise with SD 0.02. Encode both views with the running encoder and add independent latent noise of the same \(s\) to each replica. Compare training on the first replica with training on the two-replica mean at every \(s\). The first replica and its noise use paired random streams across the two arms. Both arms use clean training contexts and the same regularizer as A.

After training each replica model, estimate its per-view noise covariance on 8,704 held-out frames as half the sample covariance of the within-frame replica differences. Save covariance matrices for pixel augmentation alone and for augmentation plus injected latent noise. Report the square root of the mean diagonal as a per-coordinate latent SD. The covariance estimate for the mean is half the per-view estimate under conditional independence. The difference estimator removes any bias shared by the two views. RMS relative to the clean latent also measures that shared component. All rollout and probe metrics use clean frames.

## Results

All 36 single-threaded CPU jobs completed, with 3,000 training updates each and a maximum runtime of 353.1 seconds. Each job wrote atomic JSON updates during training, probe fitting, and at completion. Table values are mean ± sample SD over three seeds. The ratio columns average seed-level ratios. [Raw EIV runs](../../results/)

### A. Controlled target noise

| Latent SD s | Probe floor | Teacher-forced | h1 | h4 | h8 | h16 | h32 | h8 / floor | s / latent step RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.033 ± 0.018 | 0.036 ± 0.018 | 0.028 ± 0.017 | 0.079 ± 0.026 | 0.180 ± 0.035 | 0.318 ± 0.008 | 0.360 ± 0.018 | 6.12 ± 1.95 | 0.00 ± 0.00 |
| 0.1 | 0.034 ± 0.017 | 0.038 ± 0.016 | 0.029 ± 0.015 | 0.099 ± 0.016 | 0.223 ± 0.028 | 0.386 ± 0.054 | 0.417 ± 0.063 | 7.38 ± 2.50 | 0.40 ± 0.04 |
| 0.2 | 0.036 ± 0.017 | 0.042 ± 0.015 | 0.033 ± 0.016 | 0.118 ± 0.017 | 0.244 ± 0.015 | 0.417 ± 0.098 | 0.490 ± 0.202 | 7.56 ± 2.65 | 0.80 ± 0.08 |
| 0.4 | 0.039 ± 0.014 | 0.046 ± 0.011 | 0.035 ± 0.012 | 0.135 ± 0.018 | 0.271 ± 0.032 | 0.351 ± 0.055 | 0.360 ± 0.059 | 7.39 ± 1.73 | 1.54 ± 0.17 |

At \(s=0\), each seed reproduced the historical `CTX_L2` probe, teacher-forced, and free-run metrics to the stored precision. [Historical summary](../../results/ctxlen_summary.txt)

The h8 mean rose at every dose. At \(s=0.4\), h8 rose by 0.091 ± 0.007 RMSE in the paired comparison with clean training, with increases in all three seeds. The h16 and h32 means peaked at \(s=0.2\) and fell at \(s=0.4\). The h32 mean at the maximum dose returned to the clean value at table precision. The h8/floor ratio was about 21–24% higher at each noisy setting than at \(s=0\), slightly outside the descriptive band. It was similar across the three nonzero doses. Held-out per-coordinate position motion was about 0.025 RMS per step.

At fixed model parameters and clean inputs, independent zero-mean noise on a detached target adds \(s^2\) per coordinate to the expected squared loss. Its expected gradient is unchanged, so the dose response measures the effect of target noise on this finite training procedure. The clean probe floor measures position decoding error from clean latents.

### B. Replica correction

| Latent SD s | Target | Probe floor | Teacher-forced | h1 | h4 | h8 | h16 | h32 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | Single | 0.037 ± 0.016 | 0.045 ± 0.015 | 0.031 ± 0.013 | 0.118 ± 0.012 | 0.232 ± 0.015 | 0.349 ± 0.027 | 0.377 ± 0.032 |
| 0.0 | Mean | 0.036 ± 0.016 | 0.043 ± 0.015 | 0.029 ± 0.013 | 0.100 ± 0.014 | 0.205 ± 0.015 | 0.332 ± 0.032 | 0.371 ± 0.033 |
| 0.1 | Single | 0.037 ± 0.016 | 0.045 ± 0.015 | 0.032 ± 0.012 | 0.116 ± 0.012 | 0.229 ± 0.013 | 0.340 ± 0.022 | 0.361 ± 0.032 |
| 0.1 | Mean | 0.036 ± 0.015 | 0.045 ± 0.013 | 0.029 ± 0.013 | 0.111 ± 0.011 | 0.212 ± 0.011 | 0.313 ± 0.005 | 0.338 ± 0.032 |
| 0.2 | Single | 0.037 ± 0.017 | 0.045 ± 0.017 | 0.032 ± 0.013 | 0.114 ± 0.020 | 0.225 ± 0.014 | 0.326 ± 0.024 | 0.336 ± 0.016 |
| 0.2 | Mean | 0.038 ± 0.014 | 0.047 ± 0.011 | 0.032 ± 0.010 | 0.114 ± 0.007 | 0.219 ± 0.005 | 0.317 ± 0.012 | 0.338 ± 0.007 |
| 0.4 | Single | 0.039 ± 0.016 | 0.052 ± 0.014 | 0.035 ± 0.014 | 0.136 ± 0.013 | 0.249 ± 0.010 | 0.317 ± 0.020 | 0.327 ± 0.019 |
| 0.4 | Mean | 0.037 ± 0.015 | 0.047 ± 0.013 | 0.034 ± 0.012 | 0.125 ± 0.015 | 0.238 ± 0.006 | 0.346 ± 0.017 | 0.355 ± 0.041 |

Paired differences use replica mean minus single replica within each seed. Negative values favor the mean.

| Latent SD s | Δh8 | Δh16 | Δh32 |
|---:|---:|---:|---:|
| 0.0 | −0.027 ± 0.006 | −0.017 ± 0.040 | −0.006 ± 0.055 |
| 0.1 | −0.017 ± 0.023 | −0.027 ± 0.021 | −0.024 ± 0.020 |
| 0.2 | −0.006 ± 0.016 | −0.009 ± 0.035 | +0.003 ± 0.011 |
| 0.4 | −0.010 ± 0.009 | +0.029 ± 0.035 | +0.028 ± 0.059 |

The calibration applies both target rules to held-out frames for each trained encoder. Values are in latent units per coordinate.

| Latent SD s | Encoder trained with | Augmentation-only SD | Single-view SD | Two-view mean SD | Single-view RMS to clean | Two-view mean RMS to clean |
|---:|---|---:|---:|---:|---:|---:|
| 0.0 | Single | 0.329 ± 0.023 | 0.329 ± 0.023 | 0.233 ± 0.016 | 0.338 ± 0.025 | 0.246 ± 0.020 |
| 0.0 | Mean | 0.346 ± 0.024 | 0.346 ± 0.024 | 0.245 ± 0.017 | 0.355 ± 0.028 | 0.258 ± 0.022 |
| 0.1 | Single | 0.343 ± 0.031 | 0.358 ± 0.030 | 0.253 ± 0.021 | 0.367 ± 0.033 | 0.266 ± 0.025 |
| 0.1 | Mean | 0.331 ± 0.040 | 0.346 ± 0.039 | 0.245 ± 0.027 | 0.355 ± 0.042 | 0.257 ± 0.032 |
| 0.2 | Single | 0.358 ± 0.025 | 0.410 ± 0.023 | 0.290 ± 0.016 | 0.419 ± 0.026 | 0.303 ± 0.021 |
| 0.2 | Mean | 0.336 ± 0.033 | 0.391 ± 0.029 | 0.277 ± 0.021 | 0.400 ± 0.032 | 0.289 ± 0.025 |
| 0.4 | Single | 0.344 ± 0.030 | 0.527 ± 0.021 | 0.373 ± 0.015 | 0.534 ± 0.024 | 0.382 ± 0.018 |
| 0.4 | Mean | 0.361 ± 0.048 | 0.540 ± 0.033 | 0.382 ± 0.023 | 0.547 ± 0.035 | 0.391 ± 0.027 |

Averaging reduced latent RMS error relative to the clean encoding by 27–29% within every trained encoder. Training on the replica mean lowered mean h8 RMSE at all four doses, with improvement in 10 of 12 paired comparisons. The h16 and h32 effects varied across doses and seeds. At \(s=0.4\), the replica mean increased mean h16 and h32 RMSE by 0.029 and 0.028, respectively, with paired SDs of 0.035 and 0.059.

## Reproduction

Run from the repository root with the CPU environment.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 585s venv/bin/python src/codex_eiv.py \
  --mode controlled --sigma 0.2 --seed 1 --steps 3000
```

Repeat for modes `controlled`, `replica-single`, and `replica-mean`, doses `0`, `0.1`, `0.2`, and `0.4`, and seeds `1`, `2`, and `3`. The run used eight workers in parallel.
