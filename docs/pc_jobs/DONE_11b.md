# DONE_11b: JOB_11 Step 2 on test2, DESCRIPTIVE (Step 1 replay gate was FAILED: h=15 mean 3.41 px > 2.5; step1_gate.json unchanged, see DONE_11.md)
Run per PLAN_UPDATE 2026-12-09: job11b.py = job11.py with step 1 and the gate wait removed; reference = step1_replay.npz (unperturbed replay, block velocity zero). 3 CPU processes alongside JOB_10; 3139 anchors x 32 draws (seeds 71000-71031 combined with anchor index via default_rng([seed, i])) x sigma multipliers 0.5/1/2 (sigma_xy 2.5 px on agent xy and block xy, sigma_angle 0.04 rad; agent velocity unperturbed). Wall time 3 x about 660 s per process (about 33 min total).
Files (force-added): results/pc/job11/ref_ensemble_sigma{0.5,1.0,2.0}.npz with `ref_xy` (3139,3,2), `pert_xy` (3139,32,3,2) float32, `D` (3139,32,3), `anchors`, `early`, `seeds`, sigma values; step2_summary.json; step1_replay.npz; scripts, logs.
Mean D (px, mean over draws then anchors), all / early-contact:
| sigma | h=5 | h=10 | h=15 |
|---|---|---|---|
| 0.5x all | 3.64 | 6.05 | 7.87 |
| 0.5x early | 4.52 | 7.04 | 8.88 |
| 1x all | 7.44 | 12.05 | 15.21 |
| 1x early | 9.28 | 14.18 | 17.23 |
| 2x all | 15.02 | 23.94 | 29.58 |
| 2x early | 18.85 | 28.17 | 33.39 |
For scale (JOB_7, test1, 256 anchors x 8 draws): 1x all h=15 was 11.38, early 12.17; test2 gives 15.21 / 17.23. D grows about linearly with sigma here too (7.9 / 15.2 / 29.6 at h=15). All of these are labelled descriptive because the replay gate failed (unperturbed replay mean error 3.41 px at h=15, heavy tail); no rho computed, no model errors read.
Errors: none (the earlier DONE_FLAG/final.log error from the stopped run was superseded by final11b.log).
