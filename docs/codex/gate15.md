# Brief 15 — Learned-latent flow with a trained clamp

## Preregistration

This protocol was recorded before training or evaluating Brief 15 models. The two fixed settings are V0 (the Brief 13a unclamped flow recipe) and V1 (the same recipe with a trained clamp). V0 reuses the existing seed 2 and 3 checkpoints and trains seeds 4 and 5 from scratch. V1 trains seeds 2, 3, 4, and 5 from scratch. Both settings use width 8, 10,000 joint updates on the 10,000-update schedule, and 8,000 clean-position probe updates. Evaluate a model only if its held-out coordinate RMSE is at most 0.004. Record any failure and stop that model. The settings and probe gate are fixed for all four seeds.

Brief 12 parameterizes the flow endpoint as a scaled latent displacement. V1 applies `C(x) = 3 tanh(x / 3)` to that endpoint before the training loss and before each Euler update. The target, interpolant, and Euler schedule follow Brief 13a. V1 also applies `C` to the resulting next-frame latent after adding the displacement to the current latent. This final latent is measured and fed back as context. The encoder clamp is already present in both settings.

- **H1.** Drift persists under the trained clamp if and only if the V1 h24 K=3 mean 1-NN distance is at least 2× its matched real mean on every seed.
- **H2.** Report whether V1 K=64 drift is at most V1 K=3 drift at h24 on each seed. If this holds on all four seeds, the brief attributes the earlier ordering to the missing clamp. The comparison is descriptive. Report the ordering at h8 and h16 as well.

## Measurement

Use 1,024 held-out 64-frame simulator paths and 16 members per path, initialized with two real encoder frames. Draw paths and offsets in [0, 38) using NumPy seed `seed + 3000`. Use the same Gaussian noise stream (Torch seed `seed + 5000`) across K=3 and K=64 and across variants within a seed. Each encoder has its own 40,000-latent bank from the same 1,000 simulator paths, sampled with NumPy seed `seed + 15000`. The denominator at each horizon is the mean 1-NN distance from matching real frames to that bank. Measure h8, h16, and h24.

Use the Brief 14 render grid to decode each ball independently on [0, 1]² at 0.0025 spacing. Report the fractions of latent components with `z > 3` and `|z| > 3`, the fraction of decoded balls outside [0.05, 0.95]², and the fraction whose grid-decoded displacement from the preceding frame is below 0.02. The simulator slow tail uses exact simulator positions. Report marginal empirical position CRPS at h24 over the 16 members, averaged across paths, balls, and coordinates. Off-support latents can share a grid assignment, and the decoded slow tail depends on the resolution and extent of the grid. The clean grid-inversion RMSE is a diagnostic. The probe gate controls admission to rollout evaluation.

## Probe gates

| Variant | Seed | Held-out ball positions | Coordinate RMSE | Result | Checkpoint |
|---|---:|---:|---:|---|---|
| V0 | 2 | 81,920 | 0.001962 | Pass (Brief 13a) | `ckpt/gate12-flow-seed2-w8-u10000.pt` |
| V0 | 3 | 81,920 | 0.002303 | Pass (Brief 13a) | `ckpt/gate12-flow-seed3-w8-u10000.pt` |
| V0 | 4 | 81,920 | 0.002074 | Pass | `ckpt/gate15-v0-seed4-w8-u10000.pt` |
| V0 | 5 | 81,920 | 0.001938 | Pass | `ckpt/gate15-v0-seed5-w8-u10000.pt` |
| V1 | 2 | 81,920 | 0.002180 | Pass | `ckpt/gate15-v1-seed2-w8-u10000.pt` |
| V1 | 3 | 81,920 | 0.002152 | Pass | `ckpt/gate15-v1-seed3-w8-u10000.pt` |
| V1 | 4 | 81,920 | 0.002425 | Pass | `ckpt/gate15-v1-seed4-w8-u10000.pt` |
| V1 | 5 | 81,920 | 0.002242 | Pass | `ckpt/gate15-v1-seed5-w8-u10000.pt` |

## Rollout results

Each row has 32,768 decoded ball positions and displacements, 262,144 latent components, and 2,048 simulator ball displacements. CRPS is measured at h24. A dash indicates an unmeasured horizon.

| Variant | Seed | K | Horizon | Rollout 1-NN | Real 1-NN | Ratio | z > 3 | Magnitude > 3 | Outside walls | Decoded slow tail | Simulator slow tail | Position CRPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | 2 | 3 | h8 | 1.994116 | 0.835655 | 2.386× | 0.0954% (250) | 0.1415% (371) | 14.38% (4,712) | 35.76% (11,717) | 1.42% (29) | — |
| V0 | 2 | 3 | h16 | 2.438672 | 0.825907 | 2.953× | 0.2007% (526) | 0.2666% (699) | 18.44% (6,043) | 58.88% (19,293) | 1.32% (27) | — |
| V0 | 2 | 3 | h24 | 2.507122 | 0.810878 | 3.092× | 0.2369% (621) | 0.3204% (840) | 17.56% (5,755) | 66.15% (21,677) | 1.81% (37) | 0.170346 |
| V0 | 2 | 64 | h8 | 2.119679 | 0.835655 | 2.537× | 0.6290% (1,649) | 1.1410% (2,991) | 18.05% (5,916) | 21.59% (7,074) | 1.42% (29) | — |
| V0 | 2 | 64 | h16 | 3.682537 | 0.825907 | 4.459× | 3.2372% (8,486) | 5.8571% (15,354) | 21.41% (7,014) | 41.64% (13,644) | 1.32% (27) | — |
| V0 | 2 | 64 | h24 | 7.919724 | 0.810878 | 9.767× | 8.5587% (22,436) | 15.9710% (41,867) | 19.39% (6,353) | 45.52% (14,915) | 1.81% (37) | 0.190023 |
| V1 | 2 | 3 | h8 | 2.497522 | 0.812776 | 3.073× | 0.0000% (0) | 0.0000% (0) | 49.85% (16,335) | 57.55% (18,859) | 1.42% (29) | — |
| V1 | 2 | 3 | h16 | 2.601090 | 0.803941 | 3.235× | 0.0000% (0) | 0.0000% (0) | 29.65% (9,716) | 71.66% (23,481) | 1.32% (27) | — |
| V1 | 2 | 3 | h24 | 2.729179 | 0.785934 | 3.473× | 0.0000% (0) | 0.0000% (0) | 28.08% (9,202) | 80.09% (26,245) | 1.81% (37) | 0.196312 |
| V1 | 2 | 64 | h8 | 2.388471 | 0.812776 | 2.939× | 0.0000% (0) | 0.0000% (0) | 55.00% (18,024) | 52.76% (17,287) | 1.42% (29) | — |
| V1 | 2 | 64 | h16 | 2.528399 | 0.803941 | 3.145× | 0.0000% (0) | 0.0000% (0) | 29.32% (9,609) | 66.23% (21,703) | 1.32% (27) | — |
| V1 | 2 | 64 | h24 | 2.733884 | 0.785934 | 3.479× | 0.0000% (0) | 0.0000% (0) | 30.32% (9,934) | 81.99% (26,865) | 1.81% (37) | 0.239049 |
| V0 | 3 | 3 | h8 | 1.891419 | 0.760868 | 2.486× | 0.0664% (174) | 0.1553% (407) | 11.62% (3,809) | 37.61% (12,323) | 1.46% (30) | — |
| V0 | 3 | 3 | h16 | 2.469844 | 0.780433 | 3.165× | 0.1591% (417) | 0.3544% (929) | 17.12% (5,609) | 58.98% (19,326) | 0.93% (19) | — |
| V0 | 3 | 3 | h24 | 2.590255 | 0.782147 | 3.312× | 0.2216% (581) | 0.5192% (1,361) | 15.39% (5,044) | 66.04% (21,640) | 1.66% (34) | 0.166663 |
| V0 | 3 | 64 | h8 | 1.988979 | 0.760868 | 2.614× | 0.4215% (1,105) | 0.9251% (2,425) | 15.19% (4,977) | 21.89% (7,173) | 1.46% (30) | — |
| V0 | 3 | 64 | h16 | 3.712263 | 0.780433 | 4.757× | 3.3241% (8,714) | 6.3080% (16,536) | 23.14% (7,581) | 39.15% (12,830) | 0.93% (19) | — |
| V0 | 3 | 64 | h24 | 9.320512 | 0.782147 | 11.917× | 10.3588% (27,155) | 18.3311% (48,054) | 22.69% (7,436) | 44.52% (14,587) | 1.66% (34) | 0.184426 |
| V1 | 3 | 3 | h8 | 2.658037 | 0.772639 | 3.440× | 0.0000% (0) | 0.0000% (0) | 50.79% (16,643) | 52.80% (17,303) | 1.46% (30) | — |
| V1 | 3 | 3 | h16 | 2.768280 | 0.791196 | 3.499× | 0.0000% (0) | 0.0000% (0) | 37.88% (12,411) | 68.05% (22,299) | 0.93% (19) | — |
| V1 | 3 | 3 | h24 | 2.833296 | 0.792333 | 3.576× | 0.0000% (0) | 0.0000% (0) | 31.33% (10,266) | 74.33% (24,357) | 1.66% (34) | 0.199166 |
| V1 | 3 | 64 | h8 | 2.547738 | 0.772639 | 3.297× | 0.0000% (0) | 0.0000% (0) | 51.93% (17,017) | 47.22% (15,473) | 1.46% (30) | — |
| V1 | 3 | 64 | h16 | 2.669420 | 0.791196 | 3.374× | 0.0000% (0) | 0.0000% (0) | 36.49% (11,956) | 61.20% (20,055) | 0.93% (19) | — |
| V1 | 3 | 64 | h24 | 2.690019 | 0.792333 | 3.395× | 0.0000% (0) | 0.0000% (0) | 24.77% (8,115) | 77.10% (25,265) | 1.66% (34) | 0.220873 |
| V0 | 4 | 3 | h8 | 2.358673 | 0.929280 | 2.538× | 0.2243% (588) | 0.3586% (940) | 19.79% (6,485) | 39.19% (12,842) | 1.61% (33) | — |
| V0 | 4 | 3 | h16 | 2.641632 | 0.938502 | 2.815× | 0.4555% (1,194) | 0.7225% (1,894) | 20.93% (6,858) | 56.60% (18,547) | 1.42% (29) | — |
| V0 | 4 | 3 | h24 | 2.677669 | 0.943389 | 2.838× | 0.4707% (1,234) | 0.7484% (1,962) | 20.16% (6,606) | 59.82% (19,602) | 1.42% (29) | 0.168480 |
| V0 | 4 | 64 | h8 | 2.592423 | 0.929280 | 2.790× | 1.0689% (2,802) | 1.9142% (5,018) | 21.40% (7,012) | 28.31% (9,276) | 1.61% (33) | — |
| V0 | 4 | 64 | h16 | 4.881058 | 0.938502 | 5.201× | 4.6341% (12,148) | 9.1679% (24,033) | 20.06% (6,572) | 42.17% (13,819) | 1.42% (29) | — |
| V0 | 4 | 64 | h24 | 14.082740 | 0.943389 | 14.928× | 10.4759% (27,462) | 22.1764% (58,134) | 18.44% (6,041) | 43.16% (14,144) | 1.42% (29) | 0.184699 |
| V1 | 4 | 3 | h8 | 2.450424 | 1.013407 | 2.418× | 0.0000% (0) | 0.0000% (0) | 34.54% (11,318) | 56.04% (18,363) | 1.61% (33) | — |
| V1 | 4 | 3 | h16 | 2.536131 | 1.018419 | 2.490× | 0.0000% (0) | 0.0000% (0) | 18.38% (6,022) | 67.69% (22,181) | 1.42% (29) | — |
| V1 | 4 | 3 | h24 | 2.591195 | 1.040062 | 2.491× | 0.0000% (0) | 0.0000% (0) | 13.43% (4,400) | 75.82% (24,844) | 1.42% (29) | 0.192637 |
| V1 | 4 | 64 | h8 | 2.353108 | 1.013407 | 2.322× | 0.0000% (0) | 0.0000% (0) | 38.03% (12,461) | 46.32% (15,179) | 1.61% (33) | — |
| V1 | 4 | 64 | h16 | 2.465749 | 1.018419 | 2.421× | 0.0000% (0) | 0.0000% (0) | 25.12% (8,232) | 63.82% (20,914) | 1.42% (29) | — |
| V1 | 4 | 64 | h24 | 2.568807 | 1.040062 | 2.470× | 0.0000% (0) | 0.0000% (0) | 13.92% (4,560) | 80.15% (26,263) | 1.42% (29) | 0.216481 |
| V0 | 5 | 3 | h8 | 2.088936 | 0.865069 | 2.415× | 0.0286% (75) | 0.0919% (241) | 15.90% (5,211) | 34.79% (11,401) | 1.81% (37) | — |
| V0 | 5 | 3 | h16 | 2.522261 | 0.842208 | 2.995× | 0.0511% (134) | 0.1492% (391) | 25.61% (8,393) | 59.59% (19,526) | 1.22% (25) | — |
| V0 | 5 | 3 | h24 | 2.593382 | 0.841640 | 3.081× | 0.0587% (154) | 0.1846% (484) | 26.16% (8,571) | 67.10% (21,987) | 2.10% (43) | 0.176110 |
| V0 | 5 | 64 | h8 | 2.290086 | 0.865069 | 2.647× | 0.5692% (1,492) | 1.3382% (3,508) | 16.25% (5,325) | 21.93% (7,187) | 1.81% (37) | — |
| V0 | 5 | 64 | h16 | 4.305289 | 0.842208 | 5.112× | 3.6823% (9,653) | 7.8621% (20,610) | 22.18% (7,268) | 42.25% (13,844) | 1.22% (25) | — |
| V0 | 5 | 64 | h24 | 10.184564 | 0.841640 | 12.101× | 10.0529% (26,353) | 20.2206% (53,007) | 21.82% (7,151) | 46.66% (15,290) | 2.10% (43) | 0.184550 |
| V1 | 5 | 3 | h8 | 2.592405 | 0.872918 | 2.970× | 0.0000% (0) | 0.0000% (0) | 37.33% (12,232) | 49.20% (16,121) | 1.81% (37) | — |
| V1 | 5 | 3 | h16 | 2.694507 | 0.857908 | 3.141× | 0.0000% (0) | 0.0000% (0) | 26.90% (8,814) | 64.23% (21,046) | 1.22% (25) | — |
| V1 | 5 | 3 | h24 | 2.727013 | 0.846440 | 3.222× | 0.0000% (0) | 0.0000% (0) | 21.31% (6,982) | 73.97% (24,240) | 2.10% (43) | 0.191400 |
| V1 | 5 | 64 | h8 | 2.473361 | 0.872918 | 2.833× | 0.0000% (0) | 0.0000% (0) | 39.45% (12,927) | 42.19% (13,825) | 1.81% (37) | — |
| V1 | 5 | 64 | h16 | 2.620213 | 0.857908 | 3.054× | 0.0000% (0) | 0.0000% (0) | 27.00% (8,848) | 61.59% (20,182) | 1.22% (25) | — |
| V1 | 5 | 64 | h24 | 2.730931 | 0.846440 | 3.226× | 0.0000% (0) | 0.0000% (0) | 19.12% (6,265) | 78.82% (25,828) | 2.10% (43) | 0.214875 |

| Variant | Seed | Clean grid-inversion coordinate RMSE | Evaluation time (s) |
|---|---:|---:|---:|
| V0 | 2 | 0.000776 | 13.2 |
| V1 | 2 | 0.000836 | 13.3 |
| V0 | 3 | 0.000794 | 13.2 |
| V1 | 3 | 0.000763 | 13.3 |
| V0 | 4 | 0.000828 | 13.2 |
| V1 | 4 | 0.000788 | 13.3 |
| V0 | 5 | 0.000734 | 13.3 |
| V1 | 5 | 0.000765 | 13.3 |

## Preregistered results

**H1 met.** Every V1 seed exceeded 2× its matched real-latent 1-NN distance at h24 and K=3. Off-support drift persists with the trained clamp in this simulator.

**H2 ordering.** At h24, V1 K=64 drift was at most V1 K=3 drift on 2 of the 4 evaluable seeds. The all-seed criterion for attributing the earlier ordering to the missing clamp was unmet.

| Seed | V0 h24 K=3 | V0 h24 K=64 | V1 h24 K=3 | V1 h24 K=64 | V1 K=64 ≤ K=3 at h8 | h16 | h24 |
|---:|---:|---:|---:|---:|---|---|---|
| 2 | 3.092× | 9.767× | 3.473× | 3.479× | Yes | Yes | No |
| 3 | 3.312× | 11.917× | 3.576× | 3.395× | Yes | Yes | Yes |
| 4 | 2.838× | 14.928× | 2.491× | 2.470× | Yes | Yes | Yes |
| 5 | 3.081× | 12.101× | 3.222× | 3.226× | Yes | Yes | No |

## Paired h24 position CRPS

V1 increased CRPS in 8 of 8 matched comparisons and decreased it in 0. Lower CRPS is better.

| Seed | K | V0 | V1 | Relative change |
|---:|---:|---:|---:|---:|
| 2 | 3 | 0.170346 | 0.196312 | +15.24% |
| 2 | 64 | 0.190023 | 0.239049 | +25.80% |
| 3 | 3 | 0.166663 | 0.199166 | +19.50% |
| 3 | 64 | 0.184426 | 0.220873 | +19.76% |
| 4 | 3 | 0.168480 | 0.192637 | +14.34% |
| 4 | 64 | 0.184699 | 0.216481 | +17.21% |
| 5 | 3 | 0.176110 | 0.191400 | +8.68% |
| 5 | 64 | 0.184550 | 0.214875 | +16.43% |

## Verification and runtime

6 of six new checkpoints passed the probe gate. The evaluation produced 48 rollout rows and 16 h24 CRPS values. All V1 generated context frames satisfied `|z| ≤ 3`. Direct indexing of the simulator frames reproduced every simulator slow count. V0 seeds 2 and 3 reproduced the 12 Brief 14 as-is drift ratios to three decimals and all four h24 CRPS values to six decimals. A synthetic input check verified the clamp at the endpoint, inside Euler sampling, and on the final latent.

Training took 77.1–79.0 s per model on the RTX 3050 Laptop GPU. The longest probe and rollout stages took 8.7 s and 13.3 s, respectively.

Run the following commands from the repository root with the variant and seed from the tables. For V0 seeds 2 and 3 use the evaluation command with the saved checkpoints. Run evaluation after a passing probe.

```sh
venv_gpu/bin/python -B src/codex_gate15.py train --arm ARM --seed SEED --device cuda
venv_gpu/bin/python -B src/codex_gate15.py probe --arm ARM --seed SEED --device cuda
venv_gpu/bin/python -B src/codex_gate15.py evaluate --arm ARM --seed SEED --device cuda
```
