# 22. Where the official model's long-horizon error comes from (inference-only, test4, 3160 anchors) [measured 2026-12-09]
Script: src/dwr_probe.py, src/dwr_probe_shuffled.py; results/dwr_probe_test4*.json.
Exact identity (telescoping, checked to 6e-5 px): rollout error at h=15 = sum over steps k of the long-horizon impact of the k-th teacher-forced one-step residual (roll from true context ending at k with vs without the model's own one-step prediction).
| measurement | value |
|---|---|
| mean block error at h=15 (official model, readout of predicted vs true latent) | 19.3 px |
| impact of a step's residual: actual vs random direction of same size | 2.0x (median 1.7x) |
| actual vs ANOTHER anchor's residual at the same step (same kind, not state-specific) | 1.85x (median 1.6x) |
| share of total impact from the top 10% of (anchor, step) terms | 58% |
| share of the one-step training loss in those same terms | 25% |
| Spearman(one-step latent residual size, long-horizon impact) | 0.44 |
| impact of step-1 residual vs step-15 residual (same one-step size ~1.1) | 7.9 vs 1.7 px |
| sum of term sizes / size of the sum | 3.2 (terms partly cancel) |
| simulator: 2.5 px / 0.04 rad initial-state perturbation -> divergence at h=5/10/15 (test2) | 7.4 / 12.1 / 15.2 px |
Reading [A]: the physics of PushT amplifies tiny state differences (2.5 px -> 15 px in 15 steps). The model's own one-step errors are not random: they point, state by state, into the directions its rollout amplifies (1.85x more harmful than equally sized errors taken from other states). One-step training is blind to this: it weights all residuals equally, while 10% of them cause 58% of the long-horizon error. The same directions are where SVUT puts its spread, which is why SVUT works.
Implication for method (hypothesis, untested): accuracy and uncertainty are governed by one object, the learned dynamics' finite-horizon sensitivity (its leading singular directions). Candidate method: train and sample in that geometry (sensitivity-weighted one-step loss for the mean; noise of the generative predictor shaped by the same directions). Prior-art risks: rollout/multi-step training (first-order equivalent of the weighted loss), value-aware model learning (Farahmand 2017), goal-oriented dual-weighted residuals (Becker-Rannacher, numerical PDE), singular-vector ensembles (weather).
