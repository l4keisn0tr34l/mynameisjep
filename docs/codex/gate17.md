# Brief 17 — JEDI switching on learned latents

## Preregistered result at h15, K=3

**F1 failed both preregistered thresholds on all four seeds.** Switching increased the drift ratio by 15.2–49.1% and lowered latent climatology skill by 34.9–50.3 percentage points.

| Seed | F0 drift ratio | F1 drift ratio | F1 / F0 | F0 skill | F1 skill | Drift threshold | Skill threshold |
|---:|---:|---:|---:|---:|---:|---|---|
| 2 | 3.501097× | 4.502435× | 128.60% | -10.603% | -59.718% | Fail | Fail |
| 3 | 3.622233× | 4.391964× | 121.25% | -11.009% | -50.723% | Fail | Fail |
| 4 | 3.124709× | 4.657949× | 149.07% | -12.046% | -46.940% | Fail | Fail |
| 5 | 3.611029× | 4.159621× | 115.19% | -10.914% | -61.217% | Fail | Fail |

## Protocol recorded before training

F0 (encoder conditioning) and F1 (batch-level switching) are the only settings. Both train from scratch on seeds 2–5 with the Brief 15 simulator dataset (16,000 paths × 40 frames per seed), batch size 128, width-8 encoder, AdamW schedule, 10,000 joint updates, and the same variance/covariance regularizer. The encoder LR is 0.3 times the flow LR throughout the schedule. Both models see the four latest latents, oldest to newest, and retain the V1 scaled difference between the latest two. Both detach the scaled future-latent target and use the V1 clamp on encoder outputs, the endpoint used by the loss and each Euler update, and the next-frame latent returned for feedback.

A batch contains six consecutive frames per trajectory, with one supervised target at the end. Frames 0–3 form the history available to generate frame 4. F0 always uses encoded frame 4. F1 draws one Bernoulli(0.5) for the entire batch and uses either encoded frame 4 or the model's own stopped-gradient K=3 Euler sample as the newest frame in the shifted history (frames 1–4). The supervised target is encoded frame 5 in either case. The regularizer still uses the clean encodings. This adapts the batch-level rule in JEDI §3.2 (arXiv:2605.13013v1) to the testbed's one-target flow-matching objective. Appendix A.3 describes caching a denoiser reconstruction for the next training call. The implementation uses the brief's stopped-gradient K=3 sample to construct the next conditioning window within the batch. The simulator, small CNN/MLP, scaled-displacement flow and Euler integrator with no churn follow V1. The paper uses EDM preconditioning and lists churn for its stochastic experiments.

Each checkpoint needs a held-out probe coordinate RMSE ≤ 0.004 from the same 8,000-update probe as Brief 15. Stop the affected arm if a probe fails. Evaluate eligible models on 1,024 held-out paths × 16 ensemble members from four true initial frames, then self-feed. Use K=3 and 64 at h8, h15 and h24 with paired simulator and noise streams. The drift ratio divides the mean generated-to-bank 1-NN distance by the corresponding real-to-bank mean in each encoder's latent space. The independent bank uses 1,000 paths × 40 frames. Reuse Brief 16's per-ball latent energy score against independently continued perfect-model and cross-path climatology ensembles. Preregistered skill is `1 - ES(model) / ES(climatology)`. Also report skill relative to the perfect-model score using that score as the denominator. Use Brief 16's normal projection onto the complement of the true predecessor's tangent, with tangent fraction equal to its complement. Match the noise between true-history and self-fed forecasts. At step 1 their histories coincide.

**Preregistered decision.** At h15 and K=3, F1 must have at most half of F0's drift ratio and latent climatology skill at least as high as F0's on every seed. Compare full-precision results.

## Probe gates and execution

- F0 seed 2 — probe RMSE 0.00216519 (Pass), 81,920 held-out ball positions, 0 sampled batches in 10,000 updates. Train 104.7 s, probe 9.1 s. `ckpt/gate17-f0-seed2-w8-u10000.pt`.

- F0 seed 3 — probe RMSE 0.00241574 (Pass), 81,920 held-out ball positions, 0 sampled batches in 10,000 updates. Train 110.6 s, probe 8.7 s. `ckpt/gate17-f0-seed3-w8-u10000.pt`.

- F0 seed 4 — probe RMSE 0.00249830 (Pass), 81,920 held-out ball positions, 0 sampled batches in 10,000 updates. Train 111.2 s, probe 8.7 s. `ckpt/gate17-f0-seed4-w8-u10000.pt`.

- F0 seed 5 — probe RMSE 0.00256860 (Pass), 81,920 held-out ball positions, 0 sampled batches in 10,000 updates. Train 108.9 s, probe 8.7 s. `ckpt/gate17-f0-seed5-w8-u10000.pt`.

- F1 seed 2 — probe RMSE 0.00267535 (Pass), 81,920 held-out ball positions, 4,977 sampled batches in 10,000 updates. Train 112.2 s, probe 8.6 s. `ckpt/gate17-f1-seed2-w8-u10000.pt`.

- F1 seed 3 — probe RMSE 0.00332560 (Pass), 81,920 held-out ball positions, 4,978 sampled batches in 10,000 updates. Train 113.6 s, probe 8.9 s. `ckpt/gate17-f1-seed3-w8-u10000.pt`.

- F1 seed 4 — probe RMSE 0.00272743 (Pass), 81,920 held-out ball positions, 4,988 sampled batches in 10,000 updates. Train 114.6 s, probe 8.6 s. `ckpt/gate17-f1-seed4-w8-u10000.pt`.

- F1 seed 5 — probe RMSE 0.00240135 (Pass), 81,920 held-out ball positions, 4,993 sampled batches in 10,000 updates. Train 114.9 s, probe 8.7 s. `ckpt/gate17-f1-seed5-w8-u10000.pt`.

## Probe-free latent forecasts

Each cell lists h8 / h15 / h24. Smaller 1-NN ratios and energy scores are better. Higher skill is better.

| Arm | Seed | K | Generated 1-NN | Drift ratio | Model ES | Skill vs climatology | Skill vs perfect model |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 | 2 | 3 | 2.648299 / 2.842082 / 2.921863 | 3.244719 / 3.501097 / 3.611078 | 2.463067 / 2.460375 / 2.505148 | -10.640% / -10.603% / -12.513% | -182.794% / -67.506% / -30.153% |
| F0 | 2 | 64 | 2.458774 / 2.587211 / 2.836176 | 3.012511 / 3.187127 / 3.505178 | 3.064555 / 2.799187 / 2.652644 | -37.659% / -25.834% / -19.137% | -251.853% / -90.573% / -37.816% |
| F0 | 3 | 3 | 2.697884 / 2.849328 / 2.919448 | 3.511836 / 3.622233 / 3.757439 | 2.427222 / 2.465606 / 2.526533 | -9.245% / -11.009% / -13.817% | -205.568% / -71.758% / -33.951% |
| F0 | 3 | 64 | 2.474128 / 2.655365 / 2.795658 | 3.220573 / 3.375655 / 3.598116 | 3.021209 / 2.813793 / 2.669827 | -35.979% / -26.685% / -20.272% | -280.346% / -96.013% / -41.548% |
| F0 | 4 | 3 | 2.363978 / 2.560375 / 2.635500 | 2.843727 / 3.124709 / 3.192708 | 2.665091 / 2.508492 / 2.495986 | -18.559% / -12.046% / -12.002% | -198.981% / -62.765% / -29.171% |
| F0 | 4 | 64 | 2.291909 / 2.420138 / 2.512311 | 2.757033 / 2.953562 / 3.043473 | 3.207352 / 2.833872 / 2.622969 | -42.682% / -26.580% / -17.700% | -259.815% / -83.877% / -35.743% |
| F0 | 5 | 3 | 2.659398 / 2.802382 / 2.859904 | 3.394602 / 3.611029 / 3.649852 | 2.471306 / 2.466701 / 2.494784 | -11.223% / -10.914% / -12.081% | -218.287% / -73.345% / -33.697% |
| F0 | 5 | 64 | 2.472297 / 2.662935 / 2.794570 | 3.155776 / 3.431342 / 3.566472 | 3.022078 / 2.769562 / 2.650285 | -36.010% / -24.532% / -19.067% | -289.223% / -94.629% / -42.031% |
| F1 | 2 | 3 | 3.103006 / 3.499255 / 3.481666 | 3.902709 / 4.502435 / 4.432243 | 3.299409 / 3.588234 / 3.479697 | -47.521% / -59.718% / -54.870% | -293.408% / -148.928% / -82.330% |
| F1 | 2 | 64 | 3.106923 / 3.598276 / 3.495165 | 3.907635 / 4.629843 / 4.449427 | 3.474523 / 3.684188 / 3.447786 | -55.351% / -63.989% / -53.450% | -314.288% / -155.585% / -80.658% |
| F1 | 3 | 3 | 3.277659 / 3.450481 / 3.429490 | 4.275714 / 4.391964 / 4.484549 | 3.106991 / 3.382331 / 3.347706 | -38.207% / -50.723% / -49.345% | -298.785% / -139.972% / -77.263% |
| F1 | 3 | 64 | 3.243403 / 3.467032 / 3.431491 | 4.231027 / 4.413031 / 4.487166 | 3.202534 / 3.409210 / 3.253757 | -42.457% / -51.921% / -45.154% | -311.048% / -141.879% / -72.288% |
| F1 | 4 | 3 | 3.269464 / 3.453958 / 3.504155 | 4.309476 / 4.657949 / 4.692793 | 3.115167 / 3.299357 / 3.300332 | -38.921% / -46.940% / -47.671% | -275.267% / -125.039% / -73.524% |
| F1 | 4 | 64 | 3.236005 / 3.427717 / 3.413640 | 4.265374 / 4.622561 / 4.571575 | 3.285435 / 3.335754 / 3.317083 | -46.514% / -48.561% / -48.420% | -295.779% / -127.522% / -74.405% |
| F1 | 5 | 3 | 2.996675 / 3.470330 / 3.451847 | 3.555168 / 4.159621 / 4.100381 | 3.312916 / 3.582032 / 3.406612 | -49.377% / -61.217% / -52.125% | -330.149% / -155.187% / -83.290% |
| F1 | 5 | 64 | 2.977509 / 3.424390 / 3.262205 | 3.532430 / 4.104555 / 3.875109 | 3.408827 / 3.550662 / 3.261411 | -53.702% / -59.805% / -45.641% | -342.602% / -152.952% / -75.478% |

Each reference uses the arm's own encoder. A drift ratio of 1 denotes the matched real 1-NN mean. A skill of 0 denotes the matched reference energy score.

| Arm | Seed | Real 1-NN | Climatology ES | Perfect-model ES |
|---|---:|---:|---:|---:|
| F0 | 2 | 0.816188 / 0.811769 / 0.809139 | 2.226195 / 2.224516 / 2.226544 | 0.870976 / 1.468830 / 1.924768 |
| F0 | 3 | 0.768226 / 0.786622 / 0.776978 | 2.221818 / 2.221086 / 2.219817 | 0.794331 / 1.435515 / 1.886166 |
| F0 | 4 | 0.831295 / 0.819396 / 0.825475 | 2.247899 / 2.238801 / 2.228522 | 0.891390 / 1.541174 / 1.932310 |
| F0 | 5 | 0.783420 / 0.776062 / 0.783567 | 2.221948 / 2.223977 / 2.225883 | 0.776438 / 1.422999 / 1.865993 |
| F1 | 2 | 0.795090 / 0.777192 / 0.785531 | 2.236562 / 2.246608 / 2.246847 | 0.838673 / 1.441472 / 1.908464 |
| F1 | 3 | 0.766576 / 0.785635 / 0.764735 | 2.248069 / 2.244071 / 2.241597 | 0.779114 / 1.409468 / 1.888553 |
| F1 | 4 | 0.758668 / 0.741519 / 0.746710 | 2.242410 / 2.245374 / 2.234926 | 0.830119 / 1.466125 / 1.901944 |
| F1 | 5 | 0.842907 / 0.834290 / 0.841836 | 2.217817 / 2.221870 / 2.239348 | 0.770179 / 1.403689 / 1.858587 |

## Tangent and normal displacement

Cells show tangent : normal percentages at steps 1 / 8 / 15 / 24. A large normal fraction against the true predecessor's tangent can also reflect displacement along a different part of the latent manifold.

| Arm | Seed | K | Real transitions | True contexts | Self-fed contexts |
|---|---:|---:|---|---|---|
| F0 | 2 | 3 | 97.07% : 2.93% / 97.36% : 2.64% / 97.42% : 2.58% / 97.24% : 2.76% | 73.24% : 26.76% / 74.45% : 25.55% / 75.07% : 24.93% / 74.36% : 25.64% | 73.24% : 26.76% / 32.69% : 67.31% / 29.22% : 70.78% / 27.75% : 72.25% |
| F0 | 2 | 64 | 97.07% : 2.93% / 97.36% : 2.64% / 97.42% : 2.58% / 97.24% : 2.76% | 75.29% : 24.71% / 76.48% : 23.52% / 77.13% : 22.87% / 76.38% : 23.62% | 75.29% : 24.71% / 31.43% : 68.57% / 31.56% : 68.44% / 28.45% : 71.55% |
| F0 | 3 | 3 | 97.19% : 2.81% / 97.08% : 2.92% / 97.27% : 2.73% / 97.21% : 2.79% | 71.84% : 28.16% / 71.14% : 28.86% / 72.40% : 27.60% / 71.98% : 28.02% | 71.84% : 28.16% / 31.55% : 68.45% / 28.81% : 71.19% / 27.52% : 72.48% |
| F0 | 3 | 64 | 97.19% : 2.81% / 97.08% : 2.92% / 97.27% : 2.73% / 97.21% : 2.79% | 73.75% : 26.25% / 73.16% : 26.84% / 74.22% : 25.78% / 73.84% : 26.16% | 73.75% : 26.25% / 29.07% : 70.93% / 30.05% : 69.95% / 27.90% : 72.10% |
| F0 | 4 | 3 | 96.66% : 3.34% / 96.88% : 3.12% / 96.72% : 3.28% / 97.11% : 2.89% | 72.36% : 27.64% / 72.64% : 27.36% / 72.55% : 27.45% / 72.42% : 27.58% | 72.36% : 27.64% / 32.64% : 67.36% / 28.62% : 71.38% / 27.01% : 72.99% |
| F0 | 4 | 64 | 96.66% : 3.34% / 96.88% : 3.12% / 96.72% : 3.28% / 97.11% : 2.89% | 73.59% : 26.41% / 73.82% : 26.18% / 73.82% : 26.18% / 73.71% : 26.29% | 73.59% : 26.41% / 32.16% : 67.84% / 29.88% : 70.12% / 27.36% : 72.64% |
| F0 | 5 | 3 | 96.69% : 3.31% / 96.74% : 3.26% / 96.76% : 3.24% / 96.80% : 3.20% | 73.87% : 26.13% / 74.25% : 25.75% / 74.94% : 25.06% / 74.61% : 25.39% | 73.87% : 26.13% / 33.16% : 66.84% / 29.25% : 70.75% / 27.84% : 72.16% |
| F0 | 5 | 64 | 96.69% : 3.31% / 96.74% : 3.26% / 96.76% : 3.24% / 96.80% : 3.20% | 75.78% : 24.22% / 76.14% : 23.86% / 76.93% : 23.07% / 76.34% : 23.66% | 75.78% : 24.22% / 31.21% : 68.79% / 30.47% : 69.53% / 28.12% : 71.88% |
| F1 | 2 | 3 | 94.85% : 5.15% / 95.27% : 4.73% / 94.89% : 5.11% / 94.97% : 5.03% | 24.83% : 75.17% / 24.88% : 75.12% / 25.19% : 74.81% / 25.44% : 74.56% | 24.83% : 75.17% / 33.64% : 66.36% / 33.70% : 66.30% / 33.47% : 66.53% |
| F1 | 2 | 64 | 94.85% : 5.15% / 95.27% : 4.73% / 94.89% : 5.11% / 94.97% : 5.03% | 27.69% : 72.31% / 27.82% : 72.18% / 28.08% : 71.92% / 28.42% : 71.58% | 27.69% : 72.31% / 34.93% : 65.07% / 34.26% : 65.74% / 33.85% : 66.15% |
| F1 | 3 | 3 | 95.82% : 4.18% / 95.35% : 4.65% / 95.59% : 4.41% / 95.62% : 4.38% | 26.51% : 73.49% / 26.40% : 73.60% / 26.15% : 73.85% / 26.17% : 73.83% | 26.51% : 73.49% / 35.62% : 64.38% / 36.30% : 63.70% / 35.93% : 64.07% |
| F1 | 3 | 64 | 95.82% : 4.18% / 95.35% : 4.65% / 95.59% : 4.41% / 95.62% : 4.38% | 29.33% : 70.67% / 29.32% : 70.68% / 29.05% : 70.95% / 28.91% : 71.09% | 29.33% : 70.67% / 39.62% : 60.38% / 40.31% : 59.69% / 40.33% : 59.67% |
| F1 | 4 | 3 | 96.08% : 3.92% / 96.08% : 3.92% / 96.02% : 3.98% / 96.35% : 3.65% | 24.23% : 75.77% / 24.23% : 75.77% / 23.65% : 76.35% / 24.48% : 75.52% | 24.23% : 75.77% / 35.49% : 64.51% / 33.84% : 66.16% / 34.13% : 65.87% |
| F1 | 4 | 64 | 96.08% : 3.92% / 96.08% : 3.92% / 96.02% : 3.98% / 96.35% : 3.65% | 26.42% : 73.58% / 26.46% : 73.54% / 25.70% : 74.30% / 26.55% : 73.45% | 26.42% : 73.58% / 38.43% : 61.57% / 35.53% : 64.47% / 35.88% : 64.12% |
| F1 | 5 | 3 | 94.73% : 5.27% / 94.78% : 5.22% / 94.83% : 5.17% / 94.91% : 5.09% | 24.25% : 75.75% / 24.45% : 75.55% / 24.45% : 75.55% / 24.09% : 75.91% | 24.25% : 75.75% / 35.25% : 64.75% / 36.70% : 63.30% / 36.07% : 63.93% |
| F1 | 5 | 64 | 94.73% : 5.27% / 94.78% : 5.22% / 94.83% : 5.17% / 94.91% : 5.09% | 27.16% : 72.84% / 27.44% : 72.56% / 27.44% : 72.56% / 27.05% : 72.95% | 27.16% : 72.84% / 37.13% : 62.87% / 36.79% : 63.21% / 36.07% : 63.93% |

## Verification and reproduction

8 models finished 10,000 joint updates on the RTX 3050 Laptop GPU and 8 passed the probe gate. Each eligible evaluation produced six horizon rows, three latent reference rows, four true-transition geometry rows, and 16 forecast geometry rows. Evaluation took 4.9–9.1 s per checkpoint. The Jacobians passed the rank check and the geometry excluded 0 exactly stationary displacements. At step 1, true-context and self-fed geometry matched exactly. Each rollout remained within ±3. Checkpoint LR groups and the F1 event counts at each 500-update boundary matched their declared schedule and seeded Bernoulli draws. An independent CUDA replay of the seed-2 headline for each arm reproduced the rollout 1-NN, reference 1-NN, energy scores and skill within 3 × 10⁻⁶. The synthetic checks covered switching and gradients, the inherited clamp, latent metrics, simulator replay, failed-probe rejection, and exact resumption after SIGTERM.

Run from the repository root with ARM set to f0 or f1 and SEED set to 2–5. Evaluate after a passing probe. The train command resumes from the latest saved partial state if interrupted.

```sh
timeout -k 15s 530s venv_gpu/bin/python -B src/codex_gate17.py train --arm ARM --seed SEED
timeout -k 15s 530s venv_gpu/bin/python -B src/codex_gate17.py probe --arm ARM --seed SEED
timeout -k 15s 530s venv_gpu/bin/python -B src/codex_gate17.py evaluate --arm ARM --seed SEED
```
