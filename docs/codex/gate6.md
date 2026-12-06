# Brief 6 · Speed drift in free rollouts

## Design

CPU inference uses the three saved Gate 5 flow checkpoints at K=64. Each seed uses the same 1,024 simulator paths, 16 members, starting offsets and Gaussian stream as Gate 5. Each speed is the Euclidean distance between consecutive positions. The flow feeds back its raw positions, and the simulator clips at walls. The simulator assigns physical speeds in [0.02, 0.05]. Clipping can also put a realized simulator displacement below 0.02, so the observed simulator tail provides the baseline for that threshold.

The first check compares the independently measured h24 deficit against a reconstruction from all 24 steps. For each step and bin, multiply mean outgoing minus incoming speed by that bin's share of all rollout ball contexts. Add the weighted increments to the starting mean speed, which is shared by simulator and rollout. Subtract the reconstructed h24 speed from the realized h24 simulator mean, then divide by that simulator mean. Positive contributions to the deficit correspond to slowing. The simulator's own change from the shared starting speed is included in the accounting.

## Known-answer check

| Seed | Starting speed | True h24 speed | Measured h24 speed | Reconstructed h24 speed | Measured deficit | Reconstructed deficit | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.03431088 | 0.03435533 | 0.02948228 | 0.02948228 | 14.1842% | 14.1842% | 1.14e-7 |
| 2 | 0.03456794 | 0.03449513 | 0.03047954 | 0.03047954 | 11.6410% | 11.6410% | 2.16e-7 |
| 3 | 0.03455640 | 0.03456267 | 0.03305403 | 0.03305403 | 4.3649% | 4.3649% | 7.46e-8 |
| pooled | 0.03447841 | 0.03447104 | 0.03100528 | 0.03100528 | 10.0541% | 10.0541% | 1.35e-7 |

The pooled reconstruction agrees with the directly measured h24 deficit and reproduces Gate 5's 10.05% deficit to the reported precision. The mean rollouts lost 10.075 pp relative to their starting speed when expressed in units of the h24 simulator mean. The simulator's own change contributed -0.021 pp. Each seed passed the 1 pp closure tolerance.

## Speed distributions

Each horizon pools 98,304 member-ball displacements and 6,144 realized simulator-ball displacements across the three seeds.

| Horizon | Source | P1 | P5 | P25 | P50 | P75 | P95 | P99 | Below 0.02 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | rollout | 0.01441 | 0.02055 | 0.02697 | 0.03449 | 0.04203 | 0.04861 | 0.05005 | 3.31% |
| 1 | true | 0.01504 | 0.02094 | 0.02697 | 0.03446 | 0.04201 | 0.04837 | 0.04973 | 1.84% |
| 8 | rollout | 0.00597 | 0.01597 | 0.02562 | 0.03394 | 0.04176 | 0.05022 | 0.05745 | 12.43% |
| 8 | true | 0.01673 | 0.02104 | 0.02692 | 0.03444 | 0.04206 | 0.04831 | 0.04973 | 1.58% |
| 16 | rollout | 0.00148 | 0.00767 | 0.02398 | 0.03339 | 0.04159 | 0.05226 | 0.06310 | 18.00% |
| 16 | true | 0.01748 | 0.02110 | 0.02710 | 0.03456 | 0.04211 | 0.04833 | 0.04971 | 1.20% |
| 24 | rollout | 0.00067 | 0.00230 | 0.02194 | 0.03276 | 0.04120 | 0.05304 | 0.06535 | 22.23% |
| 24 | true | 0.01602 | 0.02095 | 0.02701 | 0.03460 | 0.04214 | 0.04833 | 0.04973 | 1.73% |

## Unmatched drift by incoming speed

Each step uses all 98,304 ball contexts, with one context per ensemble member and ball. The last column in the summary is the sum of each bin's weighted contribution over all 24 steps. Conditional drift is in units of 10⁻⁴ speed. Weighted contributions are in percentage points of the pooled true h24 speed.

| Incoming speed | Contexts | Share | Mean drift (×10⁻⁴) | Contribution (pp) |
| --- | --- | --- | --- | --- |
| <.02 | 330,847 | 14.02% | +17.437 | -17.024 |
| [.02,.03) | 579,729 | 24.57% | -1.258 | +2.152 |
| [.03,.04) | 737,692 | 31.27% | -3.255 | +7.087 |
| [.04,.05] | 575,613 | 24.40% | -7.806 | +13.260 |
| >.05 | 135,415 | 5.74% | -11.512 | +4.600 |

Each cell below gives the context count, conditional mean drift (×10⁻⁴), and weighted deficit contribution (pp). Rows group contexts by the speed entering the indicated forecast step.

| Step | <.02 | [.02,.03) | [.03,.04) | [.04,.05] | >.05 | Total (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,408 / +196.91 / -0.818 | 32,688 / -0.30 / +0.029 | 32,640 / -2.53 / +0.243 | 31,568 / -8.02 / +0.748 | 0 / — / 0.000 | +0.201 |
| 2 | 3,253 / +57.05 / -0.548 | 30,920 / -2.62 / +0.239 | 32,917 / -2.96 / +0.287 | 30,029 / -6.89 / +0.610 | 1,185 / -5.88 / +0.021 | +0.609 |
| 3 | 5,219 / +60.65 / -0.934 | 29,430 / -1.73 / +0.150 | 32,666 / -3.54 / +0.341 | 28,905 / -6.83 / +0.582 | 2,084 / -11.60 / +0.071 | +0.211 |
| 4 | 6,874 / +48.84 / -0.991 | 28,188 / -2.73 / +0.227 | 32,347 / -3.65 / +0.348 | 28,207 / -8.86 / +0.737 | 2,688 / -11.88 / +0.094 | +0.416 |
| 5 | 8,389 / +36.92 / -0.914 | 27,250 / -1.31 / +0.106 | 32,157 / -3.42 / +0.325 | 27,227 / -7.36 / +0.591 | 3,281 / -3.37 / +0.033 | +0.140 |
| 6 | 9,477 / +29.24 / -0.818 | 26,321 / -2.31 / +0.179 | 31,970 / -4.00 / +0.377 | 26,660 / -7.83 / +0.616 | 3,876 / -7.75 / +0.089 | +0.443 |
| 7 | 10,702 / +27.32 / -0.863 | 25,591 / -0.95 / +0.072 | 31,589 / -3.29 / +0.307 | 25,944 / -7.85 / +0.601 | 4,478 / -7.87 / +0.104 | +0.221 |
| 8 | 11,566 / +24.62 / -0.840 | 24,928 / -0.37 / +0.027 | 31,528 / -3.52 / +0.328 | 25,318 / -9.60 / +0.717 | 4,964 / -8.33 / +0.122 | +0.354 |
| 9 | 12,217 / +18.25 / -0.658 | 24,869 / -0.33 / +0.024 | 31,217 / -3.44 / +0.317 | 24,707 / -7.17 / +0.523 | 5,294 / -6.66 / +0.104 | +0.309 |
| 10 | 13,048 / +18.10 / -0.697 | 24,228 / -0.88 / +0.063 | 31,081 / -3.14 / +0.288 | 24,214 / -8.30 / +0.593 | 5,733 / -8.11 / +0.137 | +0.384 |
| 11 | 13,711 / +15.81 / -0.640 | 23,829 / -1.50 / +0.106 | 31,058 / -3.22 / +0.295 | 23,506 / -8.17 / +0.566 | 6,200 / -9.92 / +0.181 | +0.509 |
| 12 | 14,618 / +16.59 / -0.715 | 23,359 / -1.60 / +0.111 | 30,835 / -3.79 / +0.345 | 23,035 / -8.33 / +0.566 | 6,457 / -11.39 / +0.217 | +0.523 |
| 13 | 15,393 / +17.04 / -0.774 | 23,107 / -0.43 / +0.029 | 30,477 / -2.84 / +0.255 | 22,557 / -8.14 / +0.542 | 6,770 / -9.61 / +0.192 | +0.244 |
| 14 | 15,846 / +13.21 / -0.618 | 22,693 / -1.10 / +0.074 | 30,396 / -3.35 / +0.301 | 22,296 / -7.02 / +0.462 | 7,073 / -11.78 / +0.246 | +0.465 |
| 15 | 16,513 / +14.30 / -0.697 | 22,326 / -1.19 / +0.078 | 30,104 / -4.06 / +0.360 | 22,163 / -7.20 / +0.471 | 7,198 / -11.37 / +0.242 | +0.454 |
| 16 | 17,082 / +12.65 / -0.638 | 22,066 / -1.76 / +0.115 | 29,778 / -3.21 / +0.282 | 22,033 / -7.81 / +0.508 | 7,345 / -12.86 / +0.279 | +0.546 |
| 17 | 17,694 / +12.70 / -0.663 | 21,771 / -0.61 / +0.039 | 29,729 / -3.15 / +0.276 | 21,704 / -9.40 / +0.602 | 7,406 / -14.50 / +0.317 | +0.571 |
| 18 | 18,234 / +11.86 / -0.638 | 21,560 / -1.75 / +0.111 | 29,681 / -3.06 / +0.268 | 21,407 / -6.82 / +0.431 | 7,422 / -12.10 / +0.265 | +0.437 |
| 19 | 18,694 / +10.74 / -0.592 | 21,293 / -1.03 / +0.065 | 29,495 / -3.23 / +0.281 | 21,299 / -8.22 / +0.516 | 7,523 / -13.20 / +0.293 | +0.562 |
| 20 | 19,208 / +10.89 / -0.617 | 21,178 / -0.94 / +0.059 | 29,385 / -2.73 / +0.237 | 20,961 / -8.22 / +0.508 | 7,572 / -13.94 / +0.311 | +0.498 |
| 21 | 19,676 / +10.83 / -0.629 | 20,920 / -0.92 / +0.057 | 29,341 / -2.33 / +0.201 | 20,713 / -7.39 / +0.452 | 7,654 / -14.82 / +0.335 | +0.416 |
| 22 | 20,202 / +9.57 / -0.570 | 20,566 / -1.36 / +0.083 | 29,279 / -3.06 / +0.264 | 20,591 / -7.28 / +0.442 | 7,666 / -13.64 / +0.309 | +0.527 |
| 23 | 20,678 / +10.32 / -0.630 | 20,397 / -0.95 / +0.057 | 29,129 / -3.38 / +0.290 | 20,347 / -6.98 / +0.419 | 7,753 / -13.90 / +0.318 | +0.455 |
| 24 | 21,145 / +8.37 / -0.522 | 20,251 / -0.92 / +0.055 | 28,893 / -3.17 / +0.270 | 20,222 / -7.63 / +0.455 | 7,793 / -13.97 / +0.321 | +0.579 |

## Rule A · The slow tail carries most of the deficit

The next-step drift depends strongly on incoming speed. Contexts below 0.02 gained speed on average and offset 17.02 pp of loss over the rollout. Contexts above 0.05 lost speed and added 4.60 pp of deficit. The three in-range bins added 22.50 pp of deficit, with most of that loss in the fastest in-range bin.

At h24, 22.23% of rollout displacements were below 0.02, compared with 1.73% in the simulator. The rollout's fifth percentile fell from 0.02055 at h1 to 0.00230 at h24, and its 95th percentile rose above the simulator's. Flooring both distributions at 0.02 for the accounting comparison assigns 6.87 of the 10.05 pp deficit (68.3%) to excess shortfall below 0.02, leaving 3.19 pp in the floored means. This is a decomposition of the final distributions. The negative weighted contribution from already-slow inputs shows that the lower tail grew despite average speed recovery within that incoming bin. The persistent growth of the slow tail meets Rule A and supports exposure via drift below the simulator’s physical speed range.

## Three-step sampler comparison

JEDI specifies Euler sampling with three steps and S_churn = 1 for stochastic experiments. The authors built their implementation on DIAMOND, so this run uses DIAMOND’s public Atari sampler for the numerical details absent from the paper. It starts from unit Gaussian noise, uses a Karras noise ladder with σ_max = 5, σ_min = 0.002 and ρ = 7, and adds noise at every step with S_noise = 1 and γ = S_churn / 3. It calls the denoiser at nominal σ and takes the Euler step starting from the increased σ̂. The flow adapter maps the additive-noise input x to x/(1 + σ) and evaluates the saved flow at τ = 1/(1 + σ). The two K=3 arms share their starting Gaussian noise and differ only in churn. The K=64 reference uses the original flow sampler. [JEDI Appendix B and Table 3](https://arxiv.org/html/2605.13013#A2), [DIAMOND sampler](https://github.com/eloialonso/diamond/blob/main/src/models/diffusion/diffusion_sampler.py), [DIAMOND Atari settings](https://github.com/eloialonso/diamond/blob/main/config/trainer.yaml#L66-L76)

CRPS is the empirical ensemble CRPS for h24 positions, averaged over both coordinates, balls, and paths. The speed is the mean Euclidean displacement from h23 to h24.

| Sampler | Seed | h24 speed | h24 speed deficit | h24 coordinate CRPS |
|---|---:|---:|---:|---:|
| K=64 flow Euler | 1 | 0.029482 | 14.18% | 0.134589 |
| K=64 flow Euler | 2 | 0.030480 | 11.64% | 0.132373 |
| K=64 flow Euler | 3 | 0.033054 | 4.36% | 0.131191 |
| K=64 flow Euler | Pooled | 0.031005 | 10.05% | 0.132718 |
| K=3 Euler, churn 0 | 1 | 0.021276 | 38.07% | 0.195192 |
| K=3 Euler, churn 0 | 2 | 0.025426 | 26.29% | 0.188106 |
| K=3 Euler, churn 0 | 3 | 0.022726 | 34.25% | 0.197023 |
| K=3 Euler, churn 0 | Pooled | 0.023143 | 32.86% | 0.193440 |
| K=3 Euler, churn 1 | 1 | 0.017971 | 47.69% | 0.163904 |
| K=3 Euler, churn 1 | 2 | 0.022941 | 33.49% | 0.150930 |
| K=3 Euler, churn 1 | 3 | 0.020752 | 39.96% | 0.161604 |
| K=3 Euler, churn 1 | Pooled | 0.020555 | 40.37% | 0.158813 |

Churn lowered h24 coordinate CRPS by 17.9% and increased the speed deficit by 7.51 pp versus the same three-step sampler with churn set to zero. Both changes had the same sign on all three checkpoints. K=64 had the lowest speed deficit and coordinate CRPS of the three arms. The churn comparison uses DIAMOND's public sampler details for settings beyond those reported by JEDI.

## Reproduce

```sh
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  timeout 570s venv/bin/python -u src/codex_gate6.py
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  timeout 570s venv/bin/python -u src/codex_gate6.py --jedi
```
