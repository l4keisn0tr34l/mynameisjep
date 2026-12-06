# Brief 12 — Stochastic future leaks in learned latents

## Known-answer gate

Seed 1 baseline passed on attempt one. Fit a position probe on clean encoder latents and require a held-out position error of at most 0.004 units before interpreting decoded speeds. Allow at most three principled attempts.

The primary gate is coordinate RMSE on clean held-out paths, matching `testbed.py`. The probe reads one frozen latent at a time. Squared errors are pooled across paths, frames, balls, and coordinates. The evaluation paths are disjoint from both model training and probe fitting. No position supervision reaches the encoder.

The first attempt uses 64×64 two-channel Gaussian renders, 16 learned components, two context frames, and up to 10,000 joint updates. The encoder applies `3*tanh(z/3)` and both arms use the variance and covariance penalty from `testbed.py`. The flow predicts the clean scaled latent displacement with a detached target, using the same loss and sampling grid in both arms. S3 uses the earlier random-switching protocol. Half the training updates replace the latest context with one detached three-step sample from the preceding clean pair. The target remains the corresponding true next latent. Seed 1 is the first paired run. If its gate fails, use extended training for attempt two, then widen the encoder at 64×64 for attempt three.

CUDA verified with PyTorch 2.15.0+cu132 and a tensor operation on the RTX 3050 Laptop GPU (3,761 MB usable total).

The probe uses 163,840 clean training frames from 8,192 paths and 40,960 held-out frames from 2,048 other paths. Each frame has two balls. The frozen encoder and the fitted probe are saved together.

| Seed | Arm | Attempt | Joint updates | Switched updates | Coordinate RMSE | Euclidean ball RMSE | Gate |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Flow | 1 | 10,000 | 0 | 0.002389 | 0.003379 | Pass |

The first baseline fit took 98.3 seconds and its probe fit and score took 8.4 seconds. The CPU smoke check verified the 64×64 render, latent shape and clamp, channel swap consistency, stop-gradient target, regularizer gradients, and finite Euler output.

## Evaluation protocol

Use the Gate 8 cohort of 1,024 true paths and 16 members per path, with the same sampled starting offsets and paired Gaussian noise across arms and Euler step counts within each seed. A 24-step free rollout starts from two clean encoded frames. Decode each of its last two positions with the saved probe and compute the per-ball displacement norm. Score the fraction strictly below 0.02, the signed deficit `100 × (1 − model speed / true speed)`, and h24 empirical coordinate CRPS against the realized true paths. Use the raw latent predictions for feedback.

One-step inflow uses the true interior cohort from Gate 8. The incoming true speed is in [0.02, 0.05], and the last true position has wall clearance above 0.05 + 10⁻⁶. Measure displacement from the probe-decoded clean current position to the decoded generated next position. Also score clean-to-clean displacement with each probe to quantify threshold crossings caused by decoding alone.

Recompute the tail, mean speed, and inflow from exact simulator positions. For a simulator CRPS reference, branch independent continuations using the simulator's true heading and intrinsic speed at initialization. That reference uses hidden state unavailable to the model. It is scored against the same held-out truth with the same ensemble size.

**Preregistered transfer criterion.** At K=3 the baseline's h24 slow tail must be at least five times the simulator's measured tail. Report the ratio for each seed and for the pooled equal-sized cohorts. Only checkpoints passing the frozen-probe gate enter speed evaluation.
