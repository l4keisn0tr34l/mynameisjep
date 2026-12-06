# Brief 13a — Off-support drift in learned latents

## Hypothesis and stop rule

This is a new hypothesis formulated after observing seed 1. Off-support drift transfers if and only if the mean h24 Euclidean 1-nearest-neighbor distance at K=3 is at least 2× the mean held-out real-latent distance on **both** unseen baseline seeds (2 and 3). K=64 and h8/h16 are descriptive.

Brief 12's separate slow-tail criterion remains **failed**. Seed 1's K=3 h24 tail was 1.70× the simulator's tail against a required 5×. Seed 1 is excluded from the new test.

Train each seed once with the Brief 12 flow baseline (width 8, 10,000 joint updates, 10,000-update learning-rate schedule, 8,000 probe updates). Stop at the first clean held-out probe coordinate RMSE above 0.004. The probe serves only as the baseline gate.

## Measurement protocol

Reuse Brief 12's 1,024 held-out paths and 16 rollout members per path, initialized with two real encoder frames. Draw the 64-frame simulator paths and start offsets in [0, 38) from NumPy seed `seed + 3000`. Use the same Gaussian noise stream (Torch seed `seed + 5000`) for K=3 and K=64 within a seed. Feed predictions back in latent space for 24 steps. At h8, h16, and h24, measure the full 16-dimensional latent's Euclidean distance to its nearest neighbor in a fixed bank of 40,000 real encoder latents (1,000 independent 40-frame paths, NumPy seed `seed + 15000`). As in `src/manifold.py`, average the k=1 distances. Use the real frame at the matching horizon from each held-out path for the reference mean. The rollout and matched real queries share the bank.

For position diagnostics, invert the frozen encoder by nearest latent on a uniform render grid over the image field [0, 1]² with spacing 0.0025. The encoder processes the balls independently, so each predicted eight-component ball latent is matched separately. The search grid extends beyond the simulator walls. This measures positions assigned by the grid inversion and can reflect its finite resolution and image-field bounds, especially far from the real latent support. Count a ball outside the walls when either decoded coordinate is strictly below 0.05 or above 0.95. Compute the slow tail from the Euclidean displacement between the decoded positions at h−1 and h. The simulator reference uses the exact displacement in the realized held-out paths at the same horizon.

## Baseline probe gates

| Seed | Joint updates | Probe updates | Held-out ball positions | Coordinate RMSE | Result | Checkpoint |
|---:|---:|---:|---:|---:|---|---|
| 2 | 10,000 | 8,000 | 81,920 | 0.001962 | Pass | `ckpt/gate12-flow-seed2-w8-u10000.pt` |
| 3 | 10,000 | 8,000 | 81,920 | 0.002303 | Pass | `ckpt/gate12-flow-seed3-w8-u10000.pt` |

Both seeds passed on their first run. Training took 76.7 s and 79.8 s, respectively, on the RTX 3050 Laptop GPU. Run from the repository root with `venv_gpu/bin/python -B src/codex_gate12.py train --arm flow --seed SEED --updates 10000 --device cuda`, followed by the same invocation with `probe` in place of `train`.

## Rollout results

Rollout counts are out of 32,768 ball positions or displacements per row. Simulator slow counts are out of 2,048 ball displacements. The simulator has zero outside-wall positions by construction. The ratio divides the two mean 1-NN distances in each row.

| Seed | K | Horizon | Rollout 1-NN | Real 1-NN | Ratio | Outside walls | Decoded slow tail | Simulator slow tail |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | h8 | 1.994146 | 0.835671 | 2.386× | 14.47% (4,743) | 35.75% (11,716) | 1.42% (29) |
| 2 | 3 | h16 | 2.438706 | 0.825923 | 2.953× | 18.46% (6,049) | 58.88% (19,294) | 1.32% (27) |
| 2 | 3 | h24 | 2.507167 | 0.810881 | 3.092× | 17.59% (5,763) | 66.17% (21,683) | 1.81% (37) |
| 2 | 64 | h8 | 2.119701 | 0.835671 | 2.537× | 18.69% (6,125) | 21.59% (7,074) | 1.42% (29) |
| 2 | 64 | h16 | 3.682739 | 0.825923 | 4.459× | 22.47% (7,362) | 41.67% (13,654) | 1.32% (27) |
| 2 | 64 | h24 | 7.920074 | 0.810881 | 9.767× | 21.75% (7,127) | 45.56% (14,929) | 1.81% (37) |
| 3 | 3 | h8 | 1.891419 | 0.760868 | 2.486× | 11.74% (3,847) | 37.64% (12,335) | 1.46% (30) |
| 3 | 3 | h16 | 2.469844 | 0.780433 | 3.165× | 17.17% (5,626) | 58.99% (19,329) | 0.93% (19) |
| 3 | 3 | h24 | 2.590255 | 0.782147 | 3.312× | 15.45% (5,062) | 66.05% (21,642) | 1.66% (34) |
| 3 | 64 | h8 | 1.988979 | 0.760868 | 2.614× | 15.57% (5,102) | 21.92% (7,184) | 1.46% (30) |
| 3 | 64 | h16 | 3.712263 | 0.780433 | 4.757× | 23.83% (7,810) | 39.16% (12,832) | 0.93% (19) |
| 3 | 64 | h24 | 9.320512 | 0.782147 | 11.917× | 24.04% (7,876) | 44.53% (14,590) | 1.66% (34) |

**Off-support drift transfers under the stated rule.** At K=3 and h24, seed 2 reached 3.092× its real reference and seed 3 reached 3.312×. Both exceed 2×. At K=64 the corresponding descriptive ratios were 9.767× and 11.917×.

Grid inversion recovered clean held-out positions at the three horizons with coordinate RMSEs of 0.000774 and 0.000794 for seeds 2 and 3. Off-support latents can map to the same grid position even when their latent displacements differ. The large decoded slow-tail fractions describe those assigned positions and do not revise Brief 12's failed criterion. An independent NumPy calculation from directly indexed simulator frames matched every simulator slow count.

## Prior art

The proposed fine-tune starts from the flow x-prediction sampler and applies an energy score to the final output of all K sampler updates for one physical transition. Each context consists of observed frames (teacher forcing). K is drawn from {2, 3, 4, 8}, and the objective includes an interior lower-tail penalty.

**Xu et al., Tyche**, arXiv:2605.06916v2. Tyche pretrains a destination-conditioned average-velocity field with a Jacobian-vector-product target. Its calibration stage also fine-tunes on final generated samples, using terminal empirical CRPS summed over weather components (Eq. 14). Each forecast transition uses one network evaluation. The curriculum increases the number of forecast transitions from one to two, feeding each member's first prediction back as the second context. Tyche's K in Eq. 14 is ensemble size, fixed at two during training. The proposed K randomizes solver depth within an observed-context transition. The proposed interior lower-tail penalty adds targeted supervision beyond Tyche's CRPS objective. [Tyche §§4.3 and 5.1 and Appendices B.2 and C.3](https://arxiv.org/html/2605.06916v2)

**De Bortoli et al., Distributional Diffusion Models with Scoring Rules**, arXiv:2502.02483v3, ICML 2025, PMLR 267, pp. 12632–12676. Their energy diffusion loss scores stochastic denoiser draws from the clean-target posterior given a noised version of that same target at a randomly sampled diffusion time. The model takes an additional Gaussian draw to produce each posterior sample. Algorithm 1 applies the score to those direct denoiser outputs. Algorithm 2 composes reverse transitions at inference. Even in the observation-conditioned robotics experiments, the scored object is a denoised action chunk at a sampled noise level. The proposal instead scores the full K-step noise-to-next-state sampler output from a clean history and adds an interior lower-tail term. Sampling a diffusion time in their training loss serves a different purpose from sampling the number of solver updates in the proposed fine-tune. [DDM §3, Algorithms 1–2, and Appendix I.3](https://arxiv.org/html/2502.02483v3) · [ICML proceedings](https://proceedings.mlr.press/v267/de-bortoli25b.html)
