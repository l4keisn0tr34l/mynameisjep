# DONE_6c: JOB_6c (readout refit on round-tripped frames, re-score cached JOB_6b predictions). No new free-runs.
Artifacts: results/pc/job6c/ (stepF.py, step_cup_catch.json, step_reacher_easy.json, per_episode_curves_cup_catch.json, run.log). Readings fixed in STATUS.md before running. Wall time about 6.5 min (13:10-13:17); no new free-runs (decoded frames are not stored, but round-tripping cached latents is a forward pass, so I did not read the 'stop' clause as triggered).

## Cup-catch
- Readout: same MLP (2x512 GELU, seed 0), trained on round-tripped real set-A latents; accepted on held-out round-tripped set B.
- **Acceptance (positions, registered C3): PASS.** RMSE/std ball_x 0.073, ball_z 0.090, cup_x 0.088, cup_z 0.083 (JOB_6b readout through the round trip was 0.27/0.55/0.23/0.20).
- Disclosure: JOB_6c text says "every state dim". The velocity dims qvel0-3 do NOT meet 0.25 (1.12-1.23): velocity is not observable from a single frame. The registered C3 and the JOB_6b gate concern positions only, so I applied positions; if you meant all dims literally, acceptance fails and the gate is unassessed.
- Competence (above-floor, ratios [95% CI]): vs persistence 0.162 [0.101, 0.238] at h=8, 0.334 [0.248, 0.433] at h=32; vs shuffled 0.294 [0.176, 0.453], 0.501 [0.364, 0.671]. PASS.
- Drift gate: h=8 above-floor error 0.034 [0.021, 0.051] (CI excludes 0, so gate assessable). **G = 1.63, 95% CI [0.97, 2.94] -> lower bound < 1: drift NOT established** (point estimate over 1.5, CI includes 1).
- Quadrature: Q1 (sqrt of mean e^2 - mean floor^2) G = 1.36 [0.95, 2.66]; Q2 (mean of per-episode sqrt) G = 1.58 [0.99, 2.65]. Windowed (h241-256 over h5-8) G = 1.68 (descriptive, no CI).
- Shape: above-floor model error 0.005 (h=1), 0.034 (h=8), 0.057 (h=32), 0.055 (h=64), 0.057 (h=128), 0.055 (h=256): rises to about h=32, then flat. Raw floor 0.006-0.012 (now low, as expected). Per-episode curves saved (32 episodes x 256 steps). Catch/miss stratification not repeated (only 2/32 episodes with reward).
- With n=32 episodes the CI is wide; the data are compatible with both no growth and about 3x growth from h=8 to 256, but the plateau after h=32 argues against sustained drift.

## Reacher-easy
- Refit on round-tripped set A' and tested on held-out round-tripped B': **acceptance FAILS** (RMSE/std fingertip_x 0.376, fingertip_y 0.326, target_x 0.454, target_y 0.381; limit 0.25). Per JOB_6c: report and stop. Drift remains unassessed on reacher-easy. (Likely cause, speculation: 64 episodes x 128 steps of a small arm with the target occupying few pixels is too little data for the MLP; not tested.)

## Verdict (both JOB_6b and JOB_6c reported; 6c does not replace 6b)
Cup-catch now has a readout that meets the registered position acceptance, and with it the model is competent and above-floor error plateaus after h=32; G = 1.63 with CI lower bound 0.97, so the pre-registered drift gate is not met (borderline). Reacher-easy unassessed. Interpretation of the decision tree is left to the coordinator.
