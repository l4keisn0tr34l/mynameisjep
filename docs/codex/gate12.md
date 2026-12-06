# Brief 12 — Stochastic future leaks in learned latents

## Known-answer gate

The seed 1 baseline passed on attempt one. S3 failed all three attempts, triggering the stop rule. Fit a position probe on clean encoder latents and require a held-out position error of at most 0.004 units before interpreting decoded speeds. Allow at most three principled attempts.

The primary gate is coordinate RMSE on clean held-out paths, matching `testbed.py`. The probe reads one frozen latent at a time. Squared errors are pooled across paths, frames, balls, and coordinates. The evaluation paths are disjoint from both model training and probe fitting. No position supervision reaches the encoder.

The first attempt uses 64×64 two-channel Gaussian renders, 16 learned components, two context frames, and up to 10,000 joint updates. The encoder applies `3*tanh(z/3)` and both arms use the variance and covariance penalty from `testbed.py`. The flow predicts the clean scaled latent displacement with a detached target, using the same loss and sampling grid in both arms. S3 uses the earlier random-switching protocol. Half the training updates replace the latest context with one detached three-step sample from the preceding clean pair. The target remains the corresponding true next latent. Seed 1 is the first paired run. If its gate fails, use extended training for attempt two, then widen the encoder at 64×64 for attempt three.

CUDA verified with PyTorch 2.15.0+cu132 and a tensor operation on the RTX 3050 Laptop GPU (3,761 MB usable total).

The probe uses 163,840 clean training frames from 8,192 paths and 40,960 held-out frames from 2,048 other paths. Each frame has two balls. The frozen encoder and the fitted probe are saved together.

| Seed | Arm | Attempt | Joint updates | Switched updates | Coordinate RMSE | Euclidean ball RMSE | Gate |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Flow | 1 | 10,000 | 0 | 0.002389 | 0.003379 | Pass |
| 1 | S3 | 1 | 10,000 | 4,885 | 0.015379 | 0.021749 | Fail |
| 1 | S3 | 2 | 30,000 | 14,874 | 0.009730 | 0.013761 | Fail |
| 1 | S3 | 3 | 30,000 | 14,874 | 0.013342 | 0.018868 | Fail |

On held-out clean frames, S3 attempt one had a coordinate RMSE of 0.01411 in the interior and 0.01951 within 0.05 units of a wall. The corresponding flow errors were 0.00144 and 0.00445. In S3, 38.26% of clean latent components had magnitude above 2.9, compared with 0% for flow.

S3 attempt two resumes joint training to 30,000 total updates with the same encoder and probe recipe. The extra 20,000 updates took 162.5 seconds and the new probe took 8.5 seconds. The RMSE improved from 0.015379 to 0.009730, still above the cutoff.

The third and final S3 attempt doubles encoder width from 8 to 16 and trains from scratch for 30,000 updates. It keeps the 64×64 inputs, 16-component latent, variance regularizer, switching rule, and probe protocol fixed. Training took 480.2 seconds and the probe took 58.5 seconds. The wider S3 encoder scored 0.013342 coordinate RMSE. Its x and y RMSEs were 0.018131 and 0.005223. The lowest S3 RMSE across attempts was 0.009730, 2.43× the 0.004 cutoff.

The first baseline fit took 98.3 seconds and its probe fit and score took 8.4 seconds. The CPU smoke check verified the 64×64 render, latent shape and clamp, channel swap consistency, stop-gradient target, regularizer gradients, and finite Euler output.

## Evaluation protocol

Use the Gate 8 cohort of 1,024 true paths and 16 members per path, with the same sampled starting offsets and paired Gaussian noise across arms and Euler step counts within each seed. A 24-step free rollout starts from two clean encoded frames. Decode each of its last two positions with the saved probe and compute the per-ball displacement norm. Score the fraction strictly below 0.02, the signed deficit `100 × (1 − model speed / true speed)`, and h24 empirical coordinate CRPS against the realized true paths. Use the raw latent predictions for feedback.

One-step inflow uses the true interior cohort from Gate 8. The incoming true speed is in [0.02, 0.05], and the last true position has wall clearance above 0.05 + 10⁻⁶. Measure displacement from the probe-decoded clean current position to the decoded generated next position. Also score clean-to-clean displacement with each probe to quantify threshold crossings caused by decoding alone.

Recompute the tail, mean speed, and inflow from exact simulator positions. For a simulator CRPS reference, branch independent continuations using the simulator's true heading and intrinsic speed at initialization. That reference uses hidden state unavailable to the model. It is scored against the same held-out truth with the same ensemble size.

**Preregistered transfer criterion.** At K=3 the baseline's h24 slow tail must be at least five times the simulator's measured tail. Report the ratio for each seed and for the pooled equal-sized cohorts. Only checkpoints passing the frozen-probe gate enter speed evaluation.

## Seed 1 baseline result

| Arm | K | h24 slow / total | h24 tail | Signed speed deficit | h24 coordinate CRPS | One-step inflow |
|---|---:|---:|---:|---:|---:|---:|
| Simulator | — | 35 / 2,048 | 1.71% | 0.00% | 0.12341 | 0.00% (0 / 1,633) |
| Flow | 3 | 952 / 32,768 | 2.91% | −273.35% | 0.18697 | 8.16% (2,132 / 26,128) |
| Flow | 64 | 777 / 32,768 | 2.37% | −2,673.38% | 0.88894 | 9.94% (2,597 / 26,128) |

The simulator's h24 mean speed was 0.03436. The baseline K=3 tail was 1.70× the seed 1 simulator tail, below the 5× criterion. Its clean-to-clean probe control gave an h24 tail of 4.59% and one-step inflow of 27 / 1,633 (1.65%). The decoded free rollouts exhibited substantial speed overshoot.

The baseline rerun reproduced both h24 tails, the signed deficits, CRPS, and inflow counts. At h24 the fraction of ball latents with any component above 3 in magnitude was 1.55% at K=3 and 44.54% at K=64. The fraction of decoded positions outside the simulator's [0.05, 0.95] square was 30.78% at K=3 and 60.94% at K=64. The clean-position probe floor measures interpolation on true frames. The free-rollout results include extrapolation away from those frames.

An independent NumPy check indexed the same true paths directly and recovered 35 / 2,048 slow h24 displacements and zero inflow in 1,633 true interior contexts. The evaluation CLI rejected the first S3 checkpoint before sampling because its probe exceeded the cutoff.

## Outcome

The preregistered transfer criterion fell short on the scored baseline seed. Its K=3 slow tail was 2.91% against a 1.71% simulator rate, or 1.70× against the required 5×. Severe decoded speed overshoot and positions outside the walls limit what this result says about rollout calibration.

The experiment stopped after the third S3 probe failure. The recorded rollout metrics cover one baseline seed. S3 did not reach rollout scoring.

## Reproduction

Run from the repository root with `venv_gpu/bin/python -B src/codex_gate12.py`. Each training and probe invocation used a 570-second timeout. Clean latent extraction and rollout evaluation used float32 inputs. CUDA encoder training used bfloat16 autocast.

| Arm and attempt | Training arguments after `train --seed 1` | Probe arguments after `probe --seed 1` |
|---|---|---|
| Flow 1 | `--arm flow --updates 10000` | `--arm flow --updates 10000` |
| S3 1 | `--arm s3 --updates 10000` | `--arm s3 --updates 10000` |
| S3 2 | `--arm s3 --updates 30000 --schedule 30000 --resume ckpt/gate12-s3-seed1-w8-u10000.pt` | `--arm s3 --updates 30000` |
| S3 3 | `--arm s3 --width 16 --updates 30000 --schedule 30000` | `--arm s3 --width 16 --updates 30000` |

To reproduce the first flow checkpoint's scores, use `evaluate --arm flow --seed 1 --updates 10000 --k 3` and repeat with `--k 64`.
