# Experiment 8 — Target noise and replica averaging

## Design

This experiment uses the bouncing-ball simulator, learned 16-dimensional `Enc`, and deterministic two-frame predictor from `ctxlen.py`. Every run uses seeds 1, 2, or 3, 3,000 joint encoder/predictor updates, and the baseline optimizer, batch size, clean-latent regularizer, and detached target. Conditions with the same seed use the same simulated training, probe, and evaluation data. The position probe trains for 5,000 updates using 300 clean trajectories of 40 frames each. Evaluation uses 256 separate trajectories. Free runs start with two clean frames and feed back predicted latents for 32 steps. Position errors are per-coordinate RMSE. [Baseline source](../../src/ctxlen.py)

- **A. Controlled target noise.** Add independent Gaussian noise to the detached target on every update, with per-dimension latent SD \(s\) of 0, 0.1, 0.2, or 0.4. Compare the dose response at h8, h16, and h32 and compute h8 divided by clean probe-floor RMSE separately for each seed. Use a descriptive tolerance of ±20% from the clean run's mean ratio for approximate constancy.
- **B. Replica correction.** For each target frame, independently shift each view by a uniformly drawn integer offset in \(\{-1,0,1\}\) on each axis with zero padding, then add independent Gaussian pixel noise with SD 0.02. Encode both views with the running encoder and add independent latent noise of the same \(s\) to each replica. Compare training on the first replica with training on the two-replica mean at every \(s\). The first replica and its noise use paired random streams across the two arms. Both arms use clean training contexts and the same regularizer as A.

After training each replica model, estimate its per-view noise covariance on 8,704 held-out frames as half the sample covariance of the within-frame replica differences. Save covariance matrices for pixel augmentation alone and for augmentation plus injected latent noise. Report the square root of the mean diagonal as a per-coordinate latent SD. The covariance estimate for the mean is half the per-view estimate under conditional independence. The difference estimator removes any bias shared by the two views. RMS relative to the clean latent also measures that shared component. All rollout and probe metrics use clean frames.

## Results

Runs are in progress. Each job writes an atomic JSON update to `results/EIV_*.json` during training and probe fitting and as soon as evaluation finishes. Values are mean ± sample SD over three seeds. The ratio columns average seed-level ratios.

### A. Controlled target noise

| Latent SD s | Probe floor | Teacher-forced | h1 | h4 | h8 | h16 | h32 | h8 / floor | s / latent step RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.033 ± 0.018 | 0.036 ± 0.018 | 0.028 ± 0.017 | 0.079 ± 0.026 | 0.180 ± 0.035 | 0.318 ± 0.008 | 0.360 ± 0.018 | 6.12 ± 1.95 | 0.00 ± 0.00 |
| 0.1 | 0.034 ± 0.017 | 0.038 ± 0.016 | 0.029 ± 0.015 | 0.099 ± 0.016 | 0.223 ± 0.028 | 0.386 ± 0.054 | 0.417 ± 0.063 | 7.38 ± 2.50 | 0.40 ± 0.04 |

At \(s=0\), each seed reproduced the historical `CTX_L2` probe, teacher-forced, and free-run metrics to the stored precision. [Historical summary](../../results/ctxlen_summary.txt)

## Reproduction

Run from the repository root with the CPU environment.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 585s venv/bin/python src/codex_eiv.py \
  --mode controlled --sigma 0.2 --seed 1 --steps 3000
```

Repeat for modes `controlled`, `replica-single`, and `replica-mean`, doses `0`, `0.1`, `0.2`, and `0.4`, and seeds `1`, `2`, and `3`. The run used eight workers in parallel.
