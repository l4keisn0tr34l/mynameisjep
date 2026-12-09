# JOB_12 (2026-12-09, coordinator): two mechanism tests for docs/22. GPU, one job at a time. Pre-registered here; do not change any setting or rule.
Frozen LeWM encoder, official predictor (heads.Det + official_init.pt, identical to the official model). Mechanism pilots only (Arsh's main experiments are end to end, on his GPUs).
## Setup (5 min)
1. `git pull` main. Needs: ~/ext_repos/lewm_cache/pool (from JOB_10), ~/ext_repos/lewm_cache/heads/official_init.pt (from JOB_10), ~/ext_repos/LeWorldModel, the JOB_7/JOB_10 venv. New data is in the repo: docs/pc_jobs/job12_data/{test4.npz, fit_pool_half0.npz, readoutE.pt}.
2. Smoke: `python -I -B -u src/job12.py smoke > results/pc/job12/smoke.log 2>&1` (64 anchors, 60 updates; ~3 min on the laptop). It must finish and write results/pc/job12/{A_smoke,B_smoke}.json. Do not interpret smoke numbers.
## Run (in this order, one at a time)
- `python -I -B -u src/job12.py A > results/pc/job12/A.log 2>&1` (inference only; expect 20-40 min).
- `python -I -B -u src/job12.py B > results/pc/job12/B.log 2>&1` (training pilot: 3 arms x 2 seeds x 3000 updates, batch 64; expect ~1-2 h; cap 4 h; if it exceeds the cap, stop and report).
Commit results/pc/job12/*.json and *.log to pc-results, write DONE_12.md with wall times, peak GPU memory, and the JSON 'verdict' blocks copied verbatim. Do not interpret beyond that.
## Part A (inference): does shaping per-step noise by the rollout's sensitivity directions help?
Arms (4 paths each; magnitudes fitted on pool half-0 by mean energy score at h=15 on the grids in the script; scored once on test4): SVUT (initial sigma points, reference), STEP_ISO (isotropic Gaussian noise added to every predicted latent), STEP_SV (Gaussian noise in the 2-dim span of d(block xy at h=15)/d(latent at step t), every step), COMBO (SVUT + STEP_SV).
A1 PASS iff STEP_SV improves on STEP_ISO by >= 10% at h=15 with the 95% episode-bootstrap CI lower bound > 0.
A2 PASS iff COMBO beats SVUT at h=15 with CI lower bound > 0 (per-step shaped noise adds to initial-state noise).
## Part B (training pilot): does penalising each one-step error by its actual long-horizon effect beat plain and rollout training?
All arms fine-tune the official predictor from the same start, lr 5e-5 cosine, AdamW wd 1e-3, batch 64, 3000 updates, BatchNorm statistics frozen (measured: re-estimating them wrecks the official rollout), seeds 0 and 1.
P1 = plain one-step loss. RO = plain + rollout loss (15 steps, gradients through the rollout). TT = plain + per-term telescoping loss (docs/22: each one-step residual's actual effect on step 15, through the rest of the rollout with frozen weights). Extra terms are rescaled by a running average so they keep the plain loss's size (they reweight, they do not inflate).
Primary metric: deterministic block error at h=15 on test4 (readout E), seed-averaged per anchor, episode bootstrap.
B1 PASS iff TT beats P1 by >= 5% with CI lower bound > 0. B2 PASS iff TT beats RO with CI lower bound > 0. Also reported: the official model's error and each arm's wall time (unequal compute is reported, not corrected).
Disclosed before running: a linearised version of TT (tangent-linear, dual-weighted residual) was built and rejected in the laptop smoke test because the linear prediction of a real residual's 15-step effect was off by 276% at k=0 (the residuals are outside the linear regime); it is not run.
