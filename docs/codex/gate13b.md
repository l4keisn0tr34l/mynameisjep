# Brief 13b — Energy-score fine-tuning on learned latents

## Protocol recorded before evaluation

Reuse the saved Brief 12 flow baselines `ckpt/gate12-flow-seed2-w8-u10000.pt` and `ckpt/gate12-flow-seed3-w8-u10000.pt`. Freeze each encoder and update only its flow predictor. Recheck the saved coordinate probe on the original held-out paths against the 0.004 RMSE gate, and check exact encoder state equality for all fine-tuned checkpoints.

**Hyperparameter setting 1.** Use 3,000 updates per arm (as in SCORE), Brief 12's batch size of 128 and original time-weighted x-prediction flow loss. Start a fresh AdamW optimizer on the predictor, with SCORE's weight decay of 0.0001 and learning rate `0.00001 + 0.0003 * (1 - update / 3000)` for zero-indexed updates. Within each seed, all arms start from the same weights and see the same training windows, flow times, and flow noise. The frozen encoder runs in float32. Use separate RNG streams for energy-score draws and solver depth.

- **FL** uses the original flow loss. **ES** adds a weight-1 energy score on two independently sampled next-frame latents against the observed next-frame latent. Use the average of the two Euclidean distances to the target minus half their mutual distance, over all 16 components.
- **ES-self** adds a second weight-1 energy score for the second forecast transition. Feed each first-step sample into its own second-step context and detach that context. Score the resulting two samples against the second observed latent. Each update draws one solver depth uniformly from {2, 3, 4, 8}, shared across the two draws and forecast transitions. The flow objective remains teacher-forced.

Reuse the Brief 13a evaluation protocol with 1,024 held-out paths, 16 members per path, paired Gaussian draws across arms and K, and the same seed-specific bank of 40,000 real latents. At h8, h16, and h24, divide the mean latent 1-NN distance by the mean held-out real distance at the matching horizon. Count individual components strictly above 3. Also report the absolute-magnitude exceedance because the frozen encoder is bounded at both −3 and +3. Decode each ball separately by nearest latent on the 0.0025 render grid over [0, 1]² and count decoded balls outside [0.05, 0.95]². Measure marginal empirical CRPS at h1, averaged over paths and all 16 latent components.

**Preregistered gate.** For each seed (2 and 3) and sampler depth (K=3 and K=64), ES must have h24 drift ratio at most 50% of the matched FL ratio and h1 CRPS at most 105% of matched FL. Report ES-self descriptively.

## Execution

Run from the repository root with `venv_gpu/bin/python -B src/codex_gate13b.py train --seed SEED --arm ARM --device cuda` for `ARM` in `fl es es-self`. Use `probe --seed SEED --device cuda` to replay the saved probe and verify the encoder state in all three checkpoints. Then use `evaluate --seed SEED --arm ARM --k K --device cuda` with K=3 and 64. The `baseline` evaluation arm replays Brief 13a without fine-tuning. Fine-tuning checkpoints are saved atomically every 500 updates under `ckpt/gate13b-ARM-seedSEED-u3000.pt`. A training invocation resumes from the latest saved update.

Checks passed for the energy score and its gradients on known inputs, the differentiable Brief 12 sampler, the existing CRPS implementation, and the 1-NN calculation. The two ES arms share first-transition draws as well as solver depths. ES-self uses a separate noise stream for its second-transition draws. Computation used the RTX 3050 Laptop GPU and PyTorch float32 tensor storage, with high matmul precision for the model and full float32 matmul precision for neighbor search.

## Fine-tuning and probe recheck

| Seed | Arm | Updates | CUDA training time (s) | Checkpoint |
|---:|---|---:|---:|---|
| 2 | FL | 3000 | 6.2 | `ckpt/gate13b-fl-seed2-u3000.pt` |
| 2 | ES | 3000 | 17.5 | `ckpt/gate13b-es-seed2-u3000.pt` |
| 2 | ES-self | 3000 | 24.0 | `ckpt/gate13b-es-self-seed2-u3000.pt` |
| 3 | FL | 3000 | 6.1 | `ckpt/gate13b-fl-seed3-u3000.pt` |
| 3 | ES | 3000 | 15.8 | `ckpt/gate13b-es-seed3-u3000.pt` |
| 3 | ES-self | 3000 | 23.5 | `ckpt/gate13b-es-self-seed3-u3000.pt` |

| Seed | Original coordinate RMSE | Rechecked coordinate RMSE | Positions | Encoder state in all arms |
|---:|---:|---:|---:|---|
| 2 | 0.001961709 | 0.001961709 | 81,920 | Identical (pass) |
| 3 | 0.002302770 | 0.002302770 | 81,920 | Identical (pass) |

Probe rechecks reused the saved probes and their clean held-out split. Both satisfied the 0.004 coordinate RMSE gate. Rollout measurements use the frozen encoder and no trained probe.

## Probe-free rollout and calibration results

At each K and horizon, the component count is out of 262,144 and the decoded outside-wall count is out of 32,768 ball positions per arm. Wall percentages describe the position assigned by grid inversion. Their accuracy away from the real latent support depends on the grid and the nearest-latent assignment.

### Seed 2

| K | Arm | h1 latent CRPS |
|---:|---|---:|
| 3 | FL | 0.033723 |
| 3 | ES | 0.031658 |
| 3 | ES-self | 0.031995 |
| 64 | FL | 0.035698 |
| 64 | ES | 0.035831 |
| 64 | ES-self | 0.036490 |

| K | Arm | Horizon | Rollout 1-NN | Real 1-NN | Ratio | Components z > 3 | Components with magnitude > 3 | Decoded outside walls |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | FL | 8 | 1.950427 | 0.835655 | 2.334 | 0.10% (269) | 0.15% (386) | 13.99% (4,583) |
| 3 | FL | 16 | 2.414824 | 0.825907 | 2.924 | 0.22% (588) | 0.31% (815) | 17.31% (5,672) |
| 3 | FL | 24 | 2.502084 | 0.810878 | 3.086 | 0.29% (757) | 0.40% (1,048) | 15.73% (5,156) |
| 3 | ES | 8 | 1.972731 | 0.835655 | 2.361 | 0.25% (665) | 0.39% (1,015) | 16.14% (5,288) |
| 3 | ES | 16 | 2.524531 | 0.825907 | 3.057 | 0.68% (1,772) | 1.13% (2,966) | 17.84% (5,847) |
| 3 | ES | 24 | 2.757675 | 0.810878 | 3.401 | 1.16% (3,049) | 1.94% (5,083) | 15.18% (4,973) |
| 3 | ES-self | 8 | 1.982485 | 0.835655 | 2.372 | 0.25% (658) | 0.39% (1,014) | 15.70% (5,143) |
| 3 | ES-self | 16 | 2.522845 | 0.825907 | 3.055 | 0.64% (1,673) | 1.11% (2,915) | 17.65% (5,785) |
| 3 | ES-self | 24 | 2.742861 | 0.810878 | 3.383 | 1.10% (2,881) | 1.90% (4,968) | 15.34% (5,025) |
| 64 | FL | 8 | 2.040766 | 0.835655 | 2.442 | 0.55% (1,431) | 1.03% (2,712) | 16.94% (5,552) |
| 64 | FL | 16 | 3.387662 | 0.825907 | 4.102 | 2.87% (7,526) | 5.37% (14,068) | 19.96% (6,539) |
| 64 | FL | 24 | 6.539619 | 0.810878 | 8.065 | 7.66% (20,078) | 14.38% (37,691) | 17.90% (5,867) |
| 64 | ES | 8 | 2.124883 | 0.835655 | 2.543 | 0.67% (1,751) | 1.33% (3,492) | 17.76% (5,820) |
| 64 | ES | 16 | 4.293698 | 0.825907 | 5.199 | 4.34% (11,374) | 8.46% (22,188) | 19.27% (6,315) |
| 64 | ES | 24 | 14.173560 | 0.810878 | 17.479 | 12.78% (33,504) | 24.53% (64,291) | 18.54% (6,076) |
| 64 | ES-self | 8 | 2.301306 | 0.835655 | 2.754 | 0.97% (2,555) | 1.95% (5,104) | 19.23% (6,302) |
| 64 | ES-self | 16 | 6.408813 | 0.825907 | 7.760 | 7.38% (19,356) | 14.43% (37,820) | 20.83% (6,825) |
| 64 | ES-self | 24 | 30.373397 | 0.810878 | 37.457 | 20.44% (53,577) | 38.65% (101,328) | 20.95% (6,865) |

### Seed 3

| K | Arm | h1 latent CRPS |
|---:|---|---:|
| 3 | FL | 0.030958 |
| 3 | ES | 0.028537 |
| 3 | ES-self | 0.028819 |
| 64 | FL | 0.032997 |
| 64 | ES | 0.033221 |
| 64 | ES-self | 0.033304 |

| K | Arm | Horizon | Rollout 1-NN | Real 1-NN | Ratio | Components z > 3 | Components with magnitude > 3 | Decoded outside walls |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | FL | 8 | 1.838292 | 0.760868 | 2.416 | 0.08% (217) | 0.16% (413) | 11.67% (3,825) |
| 3 | FL | 16 | 2.436532 | 0.780433 | 3.122 | 0.18% (475) | 0.40% (1,053) | 16.33% (5,352) |
| 3 | FL | 24 | 2.569334 | 0.782147 | 3.285 | 0.25% (644) | 0.56% (1,457) | 14.37% (4,710) |
| 3 | ES | 8 | 1.817091 | 0.760868 | 2.388 | 0.14% (372) | 0.32% (833) | 15.16% (4,969) |
| 3 | ES | 16 | 2.543066 | 0.780433 | 3.259 | 0.61% (1,591) | 1.25% (3,287) | 19.39% (6,355) |
| 3 | ES | 24 | 2.929902 | 0.782147 | 3.746 | 1.22% (3,191) | 2.55% (6,689) | 15.86% (5,198) |
| 3 | ES-self | 8 | 1.823742 | 0.760868 | 2.397 | 0.14% (362) | 0.31% (805) | 14.62% (4,790) |
| 3 | ES-self | 16 | 2.535693 | 0.780433 | 3.249 | 0.58% (1,517) | 1.22% (3,188) | 18.98% (6,218) |
| 3 | ES-self | 24 | 2.903797 | 0.782147 | 3.713 | 1.17% (3,072) | 2.46% (6,456) | 15.72% (5,152) |
| 64 | FL | 8 | 1.916041 | 0.760868 | 2.518 | 0.40% (1,055) | 0.81% (2,118) | 14.06% (4,607) |
| 64 | FL | 16 | 3.489354 | 0.780433 | 4.471 | 2.96% (7,750) | 5.53% (14,508) | 21.72% (7,118) |
| 64 | FL | 24 | 8.116281 | 0.782147 | 10.377 | 9.30% (24,380) | 16.50% (43,245) | 21.84% (7,156) |
| 64 | ES | 8 | 1.963937 | 0.760868 | 2.581 | 0.46% (1,207) | 0.93% (2,433) | 14.83% (4,859) |
| 64 | ES | 16 | 3.896752 | 0.780433 | 4.993 | 3.76% (9,861) | 7.12% (18,671) | 22.16% (7,260) |
| 64 | ES | 24 | 10.767540 | 0.782147 | 13.767 | 11.44% (29,992) | 21.10% (55,315) | 21.06% (6,900) |
| 64 | ES-self | 8 | 1.995524 | 0.760868 | 2.623 | 0.54% (1,406) | 1.05% (2,758) | 15.78% (5,170) |
| 64 | ES-self | 16 | 4.389948 | 0.780433 | 5.625 | 4.77% (12,496) | 8.77% (22,980) | 24.29% (7,959) |
| 64 | ES-self | 24 | 14.429094 | 0.782147 | 18.448 | 14.73% (38,623) | 26.51% (69,493) | 23.02% (7,544) |

## Preregistered outcome

**ES failed the drift requirement in all four comparisons and passed the CRPS requirement in all four.** Across seeds, ES reduced h1 CRPS by 6.1–7.8% at K=3 and increased it by 0.4–0.7% at K=64. The h24 drift ratio increased by 10.2–116.7% relative to FL across the four comparisons.

| Seed | K | FL h24 ratio | ES h24 ratio | ES / FL drift | FL h1 CRPS | ES h1 CRPS | ES / FL CRPS | Drift gate | CRPS gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2 | 3 | 3.086 | 3.401 | 110.2% | 0.033723 | 0.031658 | 93.9% | Fail | Pass |
| 2 | 64 | 8.065 | 17.479 | 216.7% | 0.035698 | 0.035831 | 100.4% | Fail | Pass |
| 3 | 3 | 3.285 | 3.746 | 114.0% | 0.030958 | 0.028537 | 92.2% | Fail | Pass |
| 3 | 64 | 10.377 | 13.767 | 132.7% | 0.032997 | 0.033221 | 100.7% | Fail | Pass |

### ES-self (descriptive)

With self-fed second-transition training, h24 drift ratios were 3.383× and 37.457× for seed 2 and 3.713× and 18.448× for seed 3, at K=3 and K=64 respectively. At K=64, this arm had the highest h24 drift ratio of all three fine-tuning arms for both seeds. The corresponding h1 calibration and remaining rollout diagnostics are in the tables above.

Only hyperparameter setting 1 was run. Evaluation replays used the same trained weights and reproduced the original metrics while filling in the signed threshold counts.

## Brief 13a replay and numerical checks

The four saved-baseline evaluations reproduced all 12 published 1-NN drift ratios to three decimal places. Clean coordinate RMSE from grid inversion was 0.000776 and 0.000794 for seeds 2 and 3. Strict outside-wall counts differed from the published baseline counts by up to 774 positions out of 32,768. A float32 CUDA linspace can place the nominal 0.05 grid coordinate just below 0.05. At seed 3, K=64, h24, the strict count was 7,436. Adding the 440 decoded balls on the nominal lower boundary reproduces the published 7,876. Brief 13b constructs the nominal grid coordinates in float64 before casting for encoding and treats positions on either wall as in bounds.

All 36 fine-tuned rollout rows and 12 h1 CRPS values were present. Each seed shared the same real 1-NN reference across all arms and both K values. The longest training or evaluation subprocess took 25.8 seconds. Six fine-tuning checkpoints were saved.

