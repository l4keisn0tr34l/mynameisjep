# Brief 18 — Competence gate for learned-latent F0

## Protocol recorded before training

F0 retains the width-8 encoder, four conditioning frames, scaled latest latent difference, clamp inside the training and sampling loop, final feedback clamp, and encoder learning rate at 0.3 times the flow learning rate. All models train from scratch on the same seed-indexed Brief 17 data and schedules, with the linear learning rate schedule stretched when the update budget changes.

1. Use a width-384 predictor with four hidden-to-hidden layers, up from width 192 and two hidden-to-hidden layers, for 10,000 joint updates.
2. Keep the wider and deeper predictor and train for 30,000 joint updates.
3. Keep the width, depth, and 30,000 joint updates. Share one predictor across the two balls, with each call receiving only that ball's noise, four latent frames, and latest scaled latent difference.

Use seeds 2–5 for each attempted setting. The 8,000-update position probe must attain held-out coordinate RMSE ≤ 0.004. On passing encoders require h15, K=3 latent energy skill ≥ +10% on each seed. Skill is 1 minus model energy score divided by the matched cross-path latent climatology score. Use the Brief 16 per-ball score, averaged across 1,024 cases and two balls with 16 ensemble members and all member pairs. Use the Brief 17 four-frame holdout and original simulator, climatology and rollout noise seeds. Report decisions using full precision. Each attempt ends after recording the four seeds. Stop the sequence on a pass or after three failures.

A passing attempt unlocks F0 1-NN drift ratios at h8, h15 and h24 with K=3 and K=64, using an independent 40,000-frame real bank and horizon-matched real query distances. Measure true-context one-step error at steps 1, 8, 15 and 24 with both K values. Project prediction minus the actual next latent onto the complement of the true predecessor's per-ball tangent from Brief 16. Compare the mean per-ball normal fraction to 75% (six of eight dimensions) and the horizon-matched true transition under the same basis. For F1 retrain the winning architecture and schedule using Brief 17's batchwise 50% substitution of the latest latent with a stopped-gradient K=3 sample. At h15, K=3, require F1 drift ratio ≤ 50% of F0 and F1 skill ≥ F0 on every seed, with the same probe admission.

## Attempt 1 — 10,000 joint updates

| Seed | Probe RMSE | Model ES | Climatology ES | h15 K=3 skill | Gate |
|---:|---:|---:|---:|---:|---|
| 2 | 0.00227134 | 2.50235653 | 2.21840525 | -12.7998% | Fail |
| 3 | 0.00262435 | 2.55227304 | 2.22893953 | -14.5062% | Fail |
| 4 | 0.00251018 | 2.67390776 | 2.23543525 | -19.6146% | Fail |
| 5 | 0.00250488 | 2.62506294 | 2.23224044 | -17.5977% | Fail |

Attempt 1 competence gate **failed**.

## Attempt 2 — 30,000 joint updates

| Seed | Probe RMSE | Model ES | Climatology ES | h15 K=3 skill | Gate |
|---:|---:|---:|---:|---:|---|
| 2 | 0.00159229 | 2.53236270 | 2.21796513 | -14.1750% | Fail |
| 3 | 0.00165761 | 2.50974989 | 2.20916319 | -13.6064% | Fail |
| 4 | 0.00193885 | 2.67396998 | 2.22170877 | -20.3565% | Fail |
| 5 | 0.00198909 | 2.51576662 | 2.22759080 | -12.9367% | Fail |

Attempt 2 competence gate **failed**.

## Attempt 3 — 30,000 joint updates

| Seed | Probe RMSE | Model ES | Climatology ES | h15 K=3 skill | Gate |
|---:|---:|---:|---:|---:|---|
| 2 | 0.00136922 | 2.47317123 | 2.19506598 | -12.6696% | Fail |
| 3 | 0.00174041 | 2.46299553 | 2.20494151 | -11.7034% | Fail |
| 4 | 0.00160992 | 2.39713812 | 2.21042752 | -8.4468% | Fail |
| 5 | 0.00151800 | 2.49220943 | 2.19963551 | -13.3010% | Fail |

Attempt 3 competence gate **failed**.

## Decision

Best h15 K=3 skill was **-8.4468%** (attempt 3, seed 4). The learned-latent toy cannot answer the question in this regime.

## Verification and reproduction

All 12 checkpoints completed on the RTX 3050 Laptop GPU and passed the position probe. Recomputing skill and the all-seed decision from the checkpoint energy scores reproduced every report row. An independent CUDA replay rebuilt the Brief 17 holdout and recomputed the best score with pairwise distances in float64. It reproduced seed 4's h15 skill within 0.00002 percentage points. The predictor self-check covered output shape, clamp bounds, and equivariance to swapping the two balls in the shared predictor.

Run from the repository root. The run command uses completed checkpoints and resumes training from the latest partial checkpoint. Training saves at every 500 updates and on a handled stop.

```sh
venv_gpu/bin/python -B src/codex_gate18.py check
venv_gpu/bin/python -B src/codex_gate18.py run
```
