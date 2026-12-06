# Brief 16 — Forecast skill and latent displacement geometry

## Protocol

Inference uses the saved V0 and V1 checkpoints for seeds 2–5 and the Brief 13b FL and ES checkpoints for seeds 2–3. V0/V1 use the existing Brief 15 probe gates. FL/ES use the unchanged, probe-gated V0 encoder for each seed. All forecasts use 1,024 held-out paths, 16 members per path and the Brief 15 two-frame initial context, uniform Euler sampler at K=3 and K=64, and matched model noise streams. The headline is decoder-free latent energy skill at h15, the JEDI imagination horizon. This simulator uses a two-frame flow-matching MLP with Gaussian blobs and a small CNN. JEDI uses four conditioning frames and an EDM-preconditioned UNet, as detailed in the testbed fidelity audit.

- **Task A.** Score model and reference positions against exact simulator positions with the existing empirical coordinate CRPS. The climatology independently draws 16 whole frames with replacement from other paths at the same horizon. The perfect-model ensemble independently continues the true hidden state after the second context frame, with fresh stochastic kicks. The exact-position perfect-model score estimates the achievable full-state forecast floor at the same finite ensemble size. Apply the same render-grid decoder to the encoded reference ensembles as a check on the effect of grid decoding for real frames.
- **Task B.** Average the 8-dimensional Euclidean empirical energy score across paths and balls, using all 16-by-16 member pairs including the diagonal. Score model latents and identically encoded reference positions against the frozen encoder's true-frame latents. Skill is one minus the model score divided by the matched climatology score. Raw scores depend on the encoder, so compare skill against each model's matched reference.
- **Task C.** At prediction steps 1, 8, 15 and 24, differentiate the Gaussian render and frozen encoder with respect to each ball's true position at the start of the transition. Measure the mean per-ball ratio of squared normal displacement to squared total displacement. This uses a two-column orthonormal basis for the Jacobian's column space. True transitions provide a horizon-matched reference. Teacher-forced samples and self-fed samples use identical noise at each measured step. Step 1 starts on true contexts in both cases. Apply the preregistered feedback rule when the true-context fraction is within 20% relative of the real-transition fraction and the self-fed fraction rises with step. A true-context fraction greater than 1.5 times the reference meets the preregistered one-step defect criterion. A projection against the true tangent can also reflect along-manifold position error if the generated sample is distant from that tangent's base point.

## Findings

**At h15, latent energy skill was negative for every V0 and V1 seed at both sampler budgets.** At K=3, mean skill was −6.4% for V0 and −13.6% for V1. At K=64 it was −45.7% and −25.8%, respectively. Task B gives the fine-tuned controls and the horizon-by-horizon results.

FL and ES also fell below latent climatology in every h15 comparison. Across all 24 checkpoint and sampler combinations, latent skill was negative at both h15 and h24. At h15, V0 at K=3 beat climatology on decoded position CRPS on all four seeds while losing to climatology on latent energy score on the same seeds. Those scores assess different representations and use different distances.

**The one-step defect criterion was met in 64 of 64 teacher-forced comparisons.** Normal displacement fractions were 1.87–3.48× the reference for V0 and 5.51–10.81× for V1. The self-fed fraction increased at every measured step for all 16 seed and sampler combinations and reached 69.9–73.0% at step 24. The preregistered feedback criterion required near-reference teacher-forced fractions, and 0 of 64 comparisons met that condition. The additional growth under self-feeding shows worsening alignment with the true tangent as rollout proceeds. The diagnostic cannot quantify how much of this growth comes from off-manifold motion versus the changing tangent along a different physical trajectory.

**At h24, all decoded model CRPS values exceeded their matched climatology.** The exact-position reference was 0.1604–0.1635 for climatology and 0.1175–0.1225 for the perfect model. Across all four seeds and both sampler budgets, Brief 15's decoded model CRPS spans 0.1667–0.1900 for V0 and 0.1914–0.2390 for V1. The clean-reference encode/decode check changed CRPS by at most 0.00030 across horizons. Grid inversion can still distort generated latents outside encoder support.

## Task B — Latent forecast skill at h15

| Checkpoint | K | h8 mean skill | **h15 mean skill** | h24 mean skill | h15 seed range | h15 positive seeds |
|---|---:|---:|---:|---:|---:|---:|
| V0 | 3 | +18.4% | -6.4% | -8.0% | -11.4% to -2.1% | 0/4 |
| V0 | 64 | -1.3% | -45.7% | -102.7% | -52.9% to -38.7% | 0/4 |
| V1 | 3 | -10.6% | -13.6% | -13.7% | -15.4% to -11.6% | 0/4 |
| V1 | 64 | -30.3% | -25.8% | -23.1% | -28.1% to -22.0% | 0/4 |
| FL | 3 | +24.3% | -4.1% | -9.0% | -6.3% to -1.9% | 0/2 |
| FL | 64 | +5.7% | -40.4% | -74.6% | -45.0% to -35.9% | 0/2 |
| ES | 3 | +25.3% | -5.4% | -12.0% | -7.1% to -3.8% | 0/2 |
| ES | 64 | +1.7% | -53.9% | -141.3% | -57.6% to -50.1% | 0/2 |

Each cell below lists h8 / h15 / h24. FL and ES share their V0 seed's reference ensembles and encoder. The perfect model is also scored in latent space.

| Encoder | Seed | Climatology ES | Perfect-model ES |
|---|---:|---:|---:|
| V0 | 2 | 2.2332 / 2.2353 / 2.2290 | 0.8563 / 1.4482 / 1.9131 |
| V0 | 3 | 2.2366 / 2.2436 / 2.2506 | 0.8278 / 1.4679 / 1.9231 |
| V0 | 4 | 2.2486 / 2.2618 / 2.2526 | 0.9473 / 1.5788 / 1.9482 |
| V0 | 5 | 2.2451 / 2.2585 / 2.2560 | 0.8133 / 1.4650 / 1.9001 |
| V1 | 2 | 2.2383 / 2.2411 / 2.2322 | 0.8581 / 1.4588 / 1.9222 |
| V1 | 3 | 2.2398 / 2.2420 / 2.2486 | 0.8338 / 1.4731 / 1.9217 |
| V1 | 4 | 2.2692 / 2.2559 / 2.2447 | 0.9750 / 1.5981 / 1.9626 |
| V1 | 5 | 2.2558 / 2.2529 / 2.2517 | 0.8324 / 1.4699 / 1.8988 |

| Checkpoint | Seed | K | Model ES | Skill |
|---|---:|---:|---:|---:|
| V0 | 2 | 3 | 1.7842 / 2.3700 / 2.4105 | 20.1% / -6.0% / -8.1% |
| V0 | 2 | 64 | 2.2223 / 3.2803 / 4.2152 | 0.5% / -46.7% / -89.1% |
| V0 | 3 | 3 | 1.6434 / 2.2904 / 2.4385 | 26.5% / -2.1% / -8.4% |
| V0 | 3 | 64 | 2.0308 / 3.1109 / 4.4443 | 9.2% / -38.7% / -97.5% |
| V0 | 4 | 3 | 2.1073 / 2.5199 / 2.4286 | 6.3% / -11.4% / -7.8% |
| V0 | 4 | 64 | 2.6643 / 3.4589 / 5.1028 | -18.5% / -52.9% / -126.5% |
| V0 | 5 | 3 | 1.7800 / 2.3924 / 2.4260 | 20.7% / -5.9% / -7.5% |
| V0 | 5 | 64 | 2.1623 / 3.2587 / 4.4556 | 3.7% / -44.3% / -97.5% |
| V1 | 2 | 3 | 2.4831 / 2.5531 / 2.5558 | -10.9% / -13.9% / -14.5% |
| V1 | 2 | 64 | 2.9555 / 2.8708 / 2.8204 | -32.0% / -28.1% / -26.4% |
| V1 | 3 | 3 | 2.4612 / 2.5877 / 2.5684 | -9.9% / -15.4% / -14.2% |
| V1 | 3 | 64 | 2.8956 / 2.8712 / 2.7985 | -29.3% / -28.1% / -24.5% |
| V1 | 4 | 3 | 2.5412 / 2.5180 / 2.5352 | -12.0% / -11.6% / -12.9% |
| V1 | 4 | 64 | 3.0083 / 2.7516 / 2.7020 | -32.6% / -22.0% / -20.4% |
| V1 | 5 | 3 | 2.4719 / 2.5542 / 2.5436 | -9.6% / -13.4% / -13.0% |
| V1 | 5 | 64 | 2.8674 / 2.8137 / 2.7314 | -27.1% / -24.9% / -21.3% |
| FL | 2 | 3 | 1.7652 / 2.3750 / 2.4252 | 21.0% / -6.3% / -8.8% |
| FL | 2 | 64 | 2.2073 / 3.2412 / 3.8034 | 1.2% / -45.0% / -70.6% |
| FL | 3 | 3 | 1.6204 / 2.2870 / 2.4588 | 27.6% / -1.9% / -9.3% |
| FL | 3 | 64 | 2.0086 / 3.0481 / 4.0188 | 10.2% / -35.9% / -78.6% |
| ES | 2 | 3 | 1.7347 / 2.3937 / 2.4809 | 22.3% / -7.1% / -11.3% |
| ES | 2 | 64 | 2.2777 / 3.5225 / 5.7388 | -2.0% / -57.6% / -157.5% |
| ES | 3 | 3 | 1.6036 / 2.3286 / 2.5343 | 28.3% / -3.8% / -12.6% |
| ES | 3 | 64 | 2.1162 / 3.3682 / 5.0657 | 5.4% / -50.1% / -125.1% |

## Task C — Fraction of squared displacement normal to the true tangent

Each cell lists steps 1 / 8 / 15 / 24. The ratio column compares teacher-forced fractions to the corresponding true-transition fractions. The geometry uses 2,048 real ball transitions or 32,768 sampled ball transitions per step.

| Variant | Seed | True encoded transitions |
|---|---:|---:|
| V0 | 2 | 2.7% / 2.8% / 3.1% / 2.9% |
| V0 | 3 | 2.5% / 2.5% / 2.5% / 2.7% |
| V0 | 4 | 3.8% / 3.8% / 3.9% / 3.9% |
| V0 | 5 | 2.6% / 2.7% / 2.8% / 2.7% |
| V1 | 2 | 3.1% / 3.1% / 3.3% / 3.1% |
| V1 | 3 | 2.8% / 2.6% / 2.7% / 2.9% |
| V1 | 4 | 4.7% / 4.8% / 4.8% / 4.8% |
| V1 | 5 | 3.0% / 3.1% / 3.1% / 3.0% |

| Variant | Seed | K | Teacher-forced | Self-fed | Teacher / true |
|---|---:|---:|---:|---:|---:|
| V0 | 2 | 3 | 8.7% / 8.7% / 8.4% / 8.7% | 8.7% / 47.9% / 67.1% / 71.1% | 3.24× / 3.14× / 2.74× / 3.00× |
| V0 | 2 | 64 | 6.3% / 6.1% / 6.0% / 6.4% | 6.3% / 45.4% / 64.9% / 70.3% | 2.35× / 2.21× / 1.97× / 2.20× |
| V0 | 3 | 3 | 8.0% / 7.9% / 8.0% / 8.1% | 8.0% / 45.5% / 64.8% / 71.2% | 3.20× / 3.16× / 3.13× / 2.95× |
| V0 | 3 | 64 | 6.1% / 5.8% / 6.1% / 6.1% | 6.1% / 43.7% / 62.9% / 69.9% | 2.41× / 2.33× / 2.37× / 2.24× |
| V0 | 4 | 3 | 10.2% / 10.6% / 10.6% / 10.8% | 10.2% / 54.9% / 68.4% / 70.5% | 2.68× / 2.80× / 2.68× / 2.77× |
| V0 | 4 | 64 | 7.1% / 7.6% / 7.6% / 7.7% | 7.1% / 53.7% / 67.5% / 70.4% | 1.87× / 2.02× / 1.94× / 1.97× |
| V0 | 5 | 3 | 8.9% / 9.3% / 9.0% / 9.1% | 8.9% / 48.7% / 67.2% / 71.7% | 3.48× / 3.45× / 3.27× / 3.41× |
| V0 | 5 | 64 | 7.1% / 7.5% / 7.2% / 7.2% | 7.1% / 47.5% / 65.2% / 71.7% | 2.76× / 2.76× / 2.59× / 2.70× |
| V1 | 2 | 3 | 30.6% / 29.9% / 29.3% / 29.0% | 30.6% / 63.4% / 70.0% / 72.3% | 10.04× / 9.76× / 8.83× / 9.35× |
| V1 | 2 | 64 | 28.7% / 28.0% / 27.5% / 26.9% | 28.7% / 66.3% / 68.1% / 71.5% | 9.41× / 9.13× / 8.27× / 8.70× |
| V1 | 3 | 3 | 28.5% / 28.6% / 27.9% / 28.4% | 28.5% / 65.5% / 70.3% / 71.5% | 10.35× / 10.81× / 10.34× / 9.66× |
| V1 | 3 | 64 | 26.9% / 26.8% / 26.2% / 26.8% | 26.9% / 68.5% / 69.8% / 70.8% | 9.75× / 10.16× / 9.71× / 9.11× |
| V1 | 4 | 3 | 29.5% / 29.7% / 29.3% / 28.7% | 29.5% / 66.2% / 71.3% / 71.4% | 6.24× / 6.14× / 6.10× / 5.97× |
| V1 | 4 | 64 | 27.2% / 27.3% / 27.2% / 26.5% | 27.2% / 66.6% / 71.4% / 71.9% | 5.77× / 5.66× / 5.65× / 5.51× |
| V1 | 5 | 3 | 28.0% / 28.9% / 27.9% / 28.1% | 28.0% / 66.0% / 71.0% / 73.0% | 9.25× / 9.35× / 9.03× / 9.22× |
| V1 | 5 | 64 | 26.3% / 27.3% / 26.3% / 26.5% | 26.3% / 68.6% / 69.6% / 72.6% | 8.68× / 8.82× / 8.49× / 8.68× |

## Task A — Position CRPS

Each cell lists h8 / h15 / h24. All columns use the same marginal empirical CRPS against exact positions. Lower values are better.

| Seed | Exact-position climatology | Exact-position perfect model |
|---:|---:|---:|
| 2 | 0.162237 / 0.162361 / 0.162633 | 0.035736 / 0.079952 / 0.121624 |
| 3 | 0.160990 / 0.161259 / 0.160429 | 0.035426 / 0.078814 / 0.122499 |
| 4 | 0.161591 / 0.161040 / 0.163476 | 0.036469 / 0.080995 / 0.121840 |
| 5 | 0.163248 / 0.163868 / 0.162430 | 0.032961 / 0.075216 / 0.117463 |

| Encoder | Seed | Grid-decoded climatology | Grid-decoded perfect model |
|---|---:|---:|---:|
| V0 | 2 | 0.162240 / 0.162357 / 0.162636 | 0.036021 / 0.080102 / 0.121684 |
| V0 | 3 | 0.160989 / 0.161261 / 0.160432 | 0.035701 / 0.078948 / 0.122555 |
| V0 | 4 | 0.161591 / 0.161044 / 0.163478 | 0.036759 / 0.081135 / 0.121892 |
| V0 | 5 | 0.163245 / 0.163870 / 0.162428 | 0.033248 / 0.075362 / 0.117523 |
| V1 | 2 | 0.162240 / 0.162359 / 0.162634 | 0.036031 / 0.080104 / 0.121683 |
| V1 | 3 | 0.160986 / 0.161258 / 0.160431 | 0.035699 / 0.078951 / 0.122555 |
| V1 | 4 | 0.161591 / 0.161041 / 0.163477 | 0.036763 / 0.081129 / 0.121888 |
| V1 | 5 | 0.163246 / 0.163870 / 0.162431 | 0.033253 / 0.075364 / 0.117525 |

| Checkpoint | Seed | K | Grid-decoded model |
|---|---:|---:|---:|
| V0 | 2 | 3 | 0.074711 / 0.140281 / 0.170346 |
| V0 | 2 | 64 | 0.088973 / 0.168682 / 0.190023 |
| V0 | 3 | 3 | 0.061355 / 0.127408 / 0.166663 |
| V0 | 3 | 64 | 0.076118 / 0.157386 / 0.184426 |
| V0 | 4 | 3 | 0.098179 / 0.157159 / 0.168480 |
| V0 | 4 | 64 | 0.123843 / 0.186301 / 0.184699 |
| V0 | 5 | 3 | 0.070635 / 0.143474 / 0.176110 |
| V0 | 5 | 64 | 0.085961 / 0.164286 / 0.184550 |
| V1 | 2 | 3 | 0.180764 / 0.189378 / 0.196312 |
| V1 | 2 | 64 | 0.222930 / 0.234131 / 0.239049 |
| V1 | 3 | 3 | 0.174845 / 0.204474 / 0.199166 |
| V1 | 3 | 64 | 0.212102 / 0.231423 / 0.220873 |
| V1 | 4 | 3 | 0.159403 / 0.177421 / 0.192637 |
| V1 | 4 | 64 | 0.198095 / 0.200629 / 0.216481 |
| V1 | 5 | 3 | 0.145794 / 0.173641 / 0.191400 |
| V1 | 5 | 64 | 0.174230 / 0.207689 / 0.214875 |
| FL | 2 | 3 | 0.073394 / 0.137051 / 0.167292 |
| FL | 2 | 64 | 0.088026 / 0.165729 / 0.188303 |
| FL | 3 | 3 | 0.060639 / 0.125404 / 0.166111 |
| FL | 3 | 64 | 0.073185 / 0.153736 / 0.184906 |
| ES | 2 | 3 | 0.070875 / 0.132304 / 0.165735 |
| ES | 2 | 64 | 0.091030 / 0.173219 / 0.189966 |
| ES | 3 | 3 | 0.059883 / 0.124307 / 0.162597 |
| ES | 3 | 64 | 0.079348 / 0.166422 / 0.191816 |

| Checkpoint | K | Beats grid-decoded climatology at h8 / h15 / h24 |
|---|---:|---:|
| V0 | 3 | 4/4 / 4/4 / 0/4 |
| V0 | 64 | 4/4 / 1/4 / 0/4 |
| V1 | 3 | 2/4 / 0/4 / 0/4 |
| V1 | 64 | 0/4 / 0/4 / 0/4 |
| FL | 3 | 2/2 / 2/2 / 0/2 |
| FL | 64 | 2/2 / 1/2 / 0/2 |
| ES | 3 | 2/2 / 2/2 / 0/2 |
| ES | 64 | 2/2 / 0/2 / 0/2 |

## Verification and reproduction

Twelve checkpoint runs produced 72 rollout score rows and 72 reference score rows. The geometry evaluation produced 32 true and 128 model rows, with zero exactly stationary displacements and full-rank Jacobians at all evaluated positions. The script checks that the replayed hidden-state trajectories reproduce every simulator frame bit for bit and that no climatology member comes from its target path. Synthetic cases check CRPS, energy score and normal projection. Central finite differences at 16 two-ball positions on each of the eight encoders independently checked both tangent directions. The maximum mean squared normal fraction of these finite-difference tangent vectors was 5.45 × 10⁻¹⁰. All 16 historical V0/V1 h24 CRPS values matched Brief 15 to six decimals. Each job took 12.6–13.5 seconds on the RTX 3050 Laptop GPU.

Run from the repository root with `ARM` set to `v0` or `v1` for seeds 2–5, or `fl` or `es` for seeds 2–3. The script emits JSON lines for both sampler budgets. This checkout lacks `src/codex_gate13a.py`. The implementation reuses the frozen-encoder and grid helpers in `src/codex_gate13b.py` along with the Brief 14 decoder and Brief 15 checkpoint and sampler helpers.

```sh
timeout 540s venv_gpu/bin/python -B src/codex_gate16.py --arm ARM --seed SEED --device cuda
```
