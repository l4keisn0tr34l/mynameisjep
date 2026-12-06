# Gate 9 · One-step straight-draw slow tail

## Design recorded before inference

Reuse the Gate 7 true-context mask, three Gate 5 checkpoints, and paired Gaussian noise, with 16 members per context and 64 Euler steps. Track all draws that end below 0.02 and report the straight subset separately using Gate 7’s 30° cutoff. For each Euler state, convert the latent to displacement units with the checkpoint scale. Record the first state below 0.02, the first downward crossing after starting or moving above it, and the start of the final uninterrupted stretch below it. The initial state is scaled Gaussian noise.

Evaluate the Gate 3 wall-free posterior mean on the learned states to measure denoiser error at identical inputs. Also follow the full oracle Euler trajectory from the same context and noise to compare path norms. Report squared-vector RMSE in displacement units at every denoiser call. The random comparison uses one uniformly selected member per eligible context, with a separate comparison restricted to the contexts with at least one slow draw. The same member selection is used in both comparisons.

Select the shortest contiguous Euler interval containing the peak and at least 80% of the positive excess mean squared error of straight slow draws over the random comparison. Break ties by greater captured excess, then earlier start. Run one inference intervention on all eligible draws, substituting the oracle x-prediction within that interval. Keep the starting noise paired and report paired slow-bin entries and recoveries.

## Paired Euler paths and denoiser error

| Cohort | Draws | Mean incoming speed |
| --- | ---: | ---: |
| Slow | 1,081 | 0.02055 |
| Straight slow | 1,008 | 0.02027 |
| Random | 4,822 | 0.03486 |
| Random member of a slow-draw context | 188 | 0.02206 |

Simulator slow successors: 0/4,822.
The learned baseline had 1,081/77,152 slow draws, including 1,008 straight draws.

| Slow cohort | Crossing event | Started below | Median τ | 10th–90th percentile τ | Never crossed downward |
| --- | --- | ---: | ---: | ---: | ---: |
| All | First below | 255 | 0.406 | 0.000–1.000 | 0 |
| All | First downward crossing | 255 | 0.500 | 0.156–1.000 | 231 |
| All | Final stretch below | 255 | 0.438 | 0.000–1.000 | 0 |
| Straight | First below | 255 | 0.375 | 0.000–1.000 | 0 |
| Straight | First downward crossing | 255 | 0.500 | 0.156–1.000 | 231 |
| Straight | Final stretch below | 255 | 0.406 | 0.000–1.000 | 0 |

At τ = 1, the full oracle reference ended below 0.02 on 0/1,081 of the baseline slow draws and 0/1,008 of the baseline straight slow draws. The oracle x-prediction at τ = 63/64 on the learned state was below 0.02 on 0/1,081 baseline slow draws.

Norms are straight-slow cohort means. The error columns give √E[‖network prediction − oracle prediction‖²] on the learned states. Values are in units of 0.001 displacement.

| τ | Learned state | Oracle state | Network x | Oracle x on learned state | Oracle x on oracle state | Slow error | Straight slow error | Random error | Slow-context error | First below (all / straight) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0/64 | 31.78 | 31.78 | 18.98 | 19.25 | 19.25 | 0.43 | 0.39 | 0.33 | 0.35 | 255 / 255 |
| 1/64 | 31.25 | 31.25 | 19.00 | 19.25 | 19.25 | 0.40 | 0.36 | 0.30 | 0.32 | 11 / 11 |
| 2/64 | 30.72 | 30.72 | 19.01 | 19.25 | 19.25 | 0.36 | 0.33 | 0.28 | 0.30 | 9 / 9 |
| 3/64 | 30.20 | 30.20 | 19.02 | 19.24 | 19.24 | 0.33 | 0.31 | 0.26 | 0.28 | 9 / 9 |
| 4/64 | 29.67 | 29.67 | 19.04 | 19.24 | 19.24 | 0.31 | 0.29 | 0.25 | 0.27 | 4 / 4 |
| 5/64 | 29.15 | 29.15 | 19.04 | 19.24 | 19.24 | 0.28 | 0.27 | 0.24 | 0.26 | 12 / 12 |
| 6/64 | 28.63 | 28.63 | 19.05 | 19.23 | 19.23 | 0.27 | 0.25 | 0.24 | 0.25 | 8 / 8 |
| 7/64 | 28.12 | 28.12 | 19.06 | 19.23 | 19.23 | 0.25 | 0.24 | 0.24 | 0.25 | 6 / 6 |
| 8/64 | 27.61 | 27.61 | 19.06 | 19.22 | 19.22 | 0.24 | 0.23 | 0.25 | 0.25 | 10 / 10 |
| 9/64 | 27.10 | 27.10 | 19.06 | 19.22 | 19.22 | 0.23 | 0.22 | 0.25 | 0.25 | 8 / 8 |
| 10/64 | 26.60 | 26.60 | 19.06 | 19.22 | 19.22 | 0.23 | 0.22 | 0.26 | 0.26 | 11 / 11 |
| 11/64 | 26.10 | 26.10 | 19.06 | 19.21 | 19.21 | 0.23 | 0.22 | 0.27 | 0.27 | 11 / 11 |
| 12/64 | 25.60 | 25.60 | 19.05 | 19.21 | 19.21 | 0.24 | 0.22 | 0.28 | 0.28 | 15 / 15 |
| 13/64 | 25.11 | 25.11 | 19.04 | 19.20 | 19.20 | 0.25 | 0.23 | 0.28 | 0.29 | 14 / 14 |
| 14/64 | 24.63 | 24.63 | 19.03 | 19.20 | 19.20 | 0.26 | 0.24 | 0.29 | 0.30 | 11 / 11 |
| 15/64 | 24.15 | 24.15 | 19.02 | 19.19 | 19.19 | 0.27 | 0.25 | 0.29 | 0.31 | 8 / 8 |
| 16/64 | 23.67 | 23.68 | 19.01 | 19.19 | 19.19 | 0.28 | 0.26 | 0.30 | 0.32 | 11 / 11 |
| 17/64 | 23.21 | 23.21 | 19.00 | 19.19 | 19.19 | 0.29 | 0.28 | 0.30 | 0.33 | 14 / 14 |
| 18/64 | 22.75 | 22.75 | 18.99 | 19.18 | 19.18 | 0.31 | 0.29 | 0.31 | 0.35 | 7 / 7 |
| 19/64 | 22.29 | 22.29 | 18.98 | 19.18 | 19.18 | 0.32 | 0.31 | 0.32 | 0.36 | 13 / 13 |
| 20/64 | 21.85 | 21.85 | 18.97 | 19.17 | 19.18 | 0.34 | 0.32 | 0.34 | 0.37 | 13 / 13 |
| 21/64 | 21.41 | 21.41 | 18.96 | 19.17 | 19.17 | 0.36 | 0.34 | 0.36 | 0.38 | 14 / 14 |
| 22/64 | 20.98 | 20.98 | 18.95 | 19.17 | 19.17 | 0.37 | 0.35 | 0.40 | 0.39 | 10 / 10 |
| 23/64 | 20.56 | 20.56 | 18.95 | 19.16 | 19.17 | 0.39 | 0.36 | 0.44 | 0.40 | 19 / 19 |
| 24/64 | 20.15 | 20.14 | 18.94 | 19.16 | 19.17 | 0.41 | 0.37 | 0.49 | 0.41 | 14 / 12 |
| 25/64 | 19.75 | 19.74 | 18.95 | 19.16 | 19.16 | 0.43 | 0.38 | 0.54 | 0.42 | 21 / 21 |
| 26/64 | 19.36 | 19.34 | 18.95 | 19.16 | 19.16 | 0.45 | 0.38 | 0.59 | 0.45 | 21 / 20 |
| 27/64 | 18.98 | 18.96 | 18.96 | 19.16 | 19.16 | 0.47 | 0.38 | 0.64 | 0.48 | 18 / 16 |
| 28/64 | 18.61 | 18.59 | 18.98 | 19.16 | 19.17 | 0.48 | 0.38 | 0.67 | 0.52 | 17 / 15 |
| 29/64 | 18.25 | 18.23 | 19.00 | 19.16 | 19.17 | 0.50 | 0.37 | 0.71 | 0.57 | 21 / 16 |
| 30/64 | 17.91 | 17.88 | 19.02 | 19.16 | 19.17 | 0.51 | 0.37 | 0.74 | 0.63 | 24 / 19 |
| 31/64 | 17.58 | 17.56 | 19.05 | 19.16 | 19.18 | 0.53 | 0.37 | 0.77 | 0.70 | 23 / 16 |
| 32/64 | 17.27 | 17.24 | 19.07 | 19.17 | 19.19 | 0.55 | 0.37 | 0.79 | 0.78 | 27 / 23 |
| 33/64 | 16.97 | 16.95 | 19.11 | 19.18 | 19.20 | 0.57 | 0.39 | 0.82 | 0.87 | 32 / 20 |
| 34/64 | 16.69 | 16.67 | 19.14 | 19.19 | 19.21 | 0.59 | 0.40 | 0.85 | 0.96 | 24 / 11 |
| 35/64 | 16.43 | 16.42 | 19.18 | 19.20 | 19.22 | 0.62 | 0.43 | 0.89 | 1.05 | 14 / 7 |
| 36/64 | 16.19 | 16.18 | 19.21 | 19.22 | 19.24 | 0.67 | 0.46 | 0.94 | 1.14 | 7 / 5 |
| 37/64 | 15.97 | 15.96 | 19.25 | 19.24 | 19.26 | 0.74 | 0.49 | 1.01 | 1.23 | 13 / 10 |
| 38/64 | 15.77 | 15.77 | 19.29 | 19.26 | 19.29 | 0.82 | 0.52 | 1.09 | 1.32 | 16 / 15 |
| 39/64 | 15.61 | 15.61 | 19.32 | 19.29 | 19.32 | 0.93 | 0.55 | 1.19 | 1.42 | 13 / 13 |
| 40/64 | 15.46 | 15.48 | 19.36 | 19.32 | 19.35 | 1.07 | 0.57 | 1.29 | 1.53 | 13 / 12 |
| 41/64 | 15.35 | 15.37 | 19.39 | 19.35 | 19.38 | 1.24 | 0.59 | 1.39 | 1.67 | 7 / 5 |
| 42/64 | 15.26 | 15.29 | 19.43 | 19.39 | 19.42 | 1.45 | 0.61 | 1.48 | 1.82 | 13 / 12 |
| 43/64 | 15.20 | 15.24 | 19.46 | 19.44 | 19.47 | 1.69 | 0.62 | 1.56 | 1.99 | 11 / 11 |
| 44/64 | 15.17 | 15.21 | 19.49 | 19.49 | 19.51 | 1.97 | 0.63 | 1.62 | 2.17 | 8 / 7 |
| 45/64 | 15.17 | 15.22 | 19.52 | 19.54 | 19.57 | 2.28 | 0.65 | 1.66 | 2.35 | 5 / 5 |
| 46/64 | 15.20 | 15.26 | 19.54 | 19.60 | 19.63 | 2.61 | 0.68 | 1.68 | 2.55 | 10 / 10 |
| 47/64 | 15.26 | 15.33 | 19.57 | 19.66 | 19.70 | 2.95 | 0.73 | 1.72 | 2.77 | 4 / 3 |
| 48/64 | 15.35 | 15.42 | 19.60 | 19.72 | 19.78 | 3.26 | 0.81 | 1.76 | 3.02 | 6 / 6 |
| 49/64 | 15.46 | 15.56 | 19.62 | 19.79 | 19.87 | 3.53 | 0.91 | 1.80 | 3.27 | 5 / 5 |
| 50/64 | 15.61 | 15.72 | 19.65 | 19.86 | 19.96 | 3.75 | 1.05 | 1.81 | 3.52 | 5 / 5 |
| 51/64 | 15.78 | 15.91 | 19.68 | 19.93 | 20.03 | 3.91 | 1.22 | 1.81 | 3.74 | 8 / 8 |
| 52/64 | 15.98 | 16.13 | 19.72 | 20.00 | 20.09 | 4.06 | 1.41 | 1.80 | 3.93 | 8 / 8 |
| 53/64 | 16.20 | 16.38 | 19.75 | 20.06 | 20.13 | 4.19 | 1.61 | 1.80 | 4.08 | 6 / 6 |
| 54/64 | 16.44 | 16.65 | 19.79 | 20.12 | 20.16 | 4.26 | 1.77 | 1.77 | 4.20 | 5 / 5 |
| 55/64 | 16.71 | 16.95 | 19.83 | 20.16 | 20.19 | 4.26 | 1.85 | 1.74 | 4.28 | 5 / 5 |
| 56/64 | 17.01 | 17.26 | 19.87 | 20.19 | 20.22 | 4.23 | 1.87 | 1.68 | 4.05 | 4 / 4 |
| 57/64 | 17.32 | 17.59 | 19.91 | 20.22 | 20.24 | 3.99 | 1.84 | 1.55 | 3.09 | 4 / 4 |
| 58/64 | 17.66 | 17.93 | 19.95 | 20.23 | 20.25 | 3.87 | 1.77 | 1.49 | 3.10 | 7 / 6 |
| 59/64 | 18.01 | 18.29 | 19.98 | 20.24 | 20.25 | 3.70 | 1.66 | 1.42 | 3.04 | 2 / 2 |
| 60/64 | 18.38 | 18.66 | 19.99 | 20.25 | 20.26 | 3.51 | 1.53 | 1.34 | 2.93 | 0 / 0 |
| 61/64 | 18.77 | 19.05 | 19.98 | 20.26 | 20.26 | 3.30 | 1.41 | 1.27 | 2.79 | 1 / 1 |
| 62/64 | 19.16 | 19.45 | 19.92 | 20.26 | 20.27 | 3.06 | 1.24 | 1.18 | 2.61 | 0 / 0 |
| 63/64 | 19.53 | 19.85 | 19.75 | 20.27 | 20.27 | 2.77 | 1.07 | 1.10 | 2.41 | 3 / 3 |
| 64/64 | 19.75 | 20.27 | — | — | — | — | — | — | — | 133 / 133 |

The peak excess squared error occurs at τ = 57/64. The selected window is **55/64 through 60/64, inclusive**, which captures 85.6% of the positive excess (6 of 64 calls).


Among the 1,008 straight slow draws, 255 started below 0.02 in scaled Gaussian noise and 133 first entered the bin at τ = 1. The median first downward crossing among the 777 straight slow draws with a crossing was τ = 0.50. The mean learned and paired oracle state norms both reached about 0.0152 near τ = 44/64. At τ = 63/64, the mean straight-slow network x-prediction was 0.01975 and the oracle x-prediction on the same learned state was 0.02027. The final Euler update takes the x-prediction as the endpoint.

The straight-slow vector RMSE at the peak excess step (57/64) was 0.00184, versus 0.00155 for random contexts. The random members of slow-draw contexts had substantially larger errors than the population comparison late in the path, peaking at 0.00428 at 55/64. Straight slow draws had a mean incoming speed of 0.02027, close to the support boundary. The comparison with random interior contexts combines denoiser error with that difference in incoming speed. The window rule follows excess vector error and can leave a smaller but threshold-relevant norm deficit outside the chosen interval.

## Localized oracle intervention

| Seed | Eligible draws | Baseline slow | Oracle-window slow | Recovered | New slow | Straight slow, before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26,128 | 306 (1.171%) | 280 (1.072%) | 33 | 7 | 287 → 268 |
| 2 | 25,536 | 344 (1.347%) | 309 (1.210%) | 38 | 3 | 313 → 293 |
| 3 | 25,488 | 431 (1.691%) | 412 (1.616%) | 30 | 11 | 408 → 403 |
| Pooled | 77,152 | 1,081 (1.401%) | 1,001 (1.297%) | 101 | 21 | 1,008 → 964 |

The six-call substitution reduced slow mass by 0.104 percentage points, or 7.4% relative. It recovered 101 baseline slow draws and introduced 21 new ones. Straight slow draws fell by 44, from 1,008 to 964.

The selected interval accounts for a small part of the tail. The paired full-oracle reference cleared all 1,081 original slow draws using the same Euler grid, and the oracle evaluated directly on the learned state at the last step gave a norm of at least 0.02 for every one of them. Together these trace results point to the remaining learned x-predictions, particularly the final prediction that determines the endpoint, as a source of the residual. The six-call intervention leaves those final predictions in place. The full-oracle reference covers the baseline slow cohort for this comparison, so the experiment does not estimate a population-wide full-oracle slow fraction.

## Reproduction

From the repository root, run the path diagnostic and then the one selected substitution. Both used single-threaded CPU inference on seeds 1–3. The diagnostic passed Gate 3’s posterior-mean known-answer check and verified that the traced network endpoints and slow classifications agreed with the existing sampler. The oracle uses Gate 3’s float64 angular quadrature.

```sh
timeout 570s venv/bin/python -B src/codex_gate9.py
timeout 570s venv/bin/python -B src/codex_gate9.py --oracle-window 55 60
```
