# DONE_6: JOB_6, MMBench2 base world model on DMControl cup-catch as a long-horizon testbed (PC worker report)
Artifacts: results/pc/job6/ (scripts stepA_determinism.py, stepB_load_predict.py, stepC.py, run_combo.sh; results stepA_result.json, stepB_result.json, stepC1_vram.json, stepC3_readout.json, stepC4_competence.json, stepC5_diagnostic.json, stepC6_competence_roundtrip.json; notes STEPS_AB_NOTES.md; logs). Checkpoints and data stay on disk (~/ext_repos/job6: 2.8 GB venv+checkpoints, 0.35 GB data, 0.55 GB latents/predictions; cap 5 GB). Acceptance criteria were not changed.

## Outcome against the pre-registered criteria (JOB_6.md)
| Step | Criterion | Result |
|---|---|---|
| A determinism | two runs identical to 1e-9 | **PASS** (max diff 0.0; caveat: pip dm_control 1.0.53 / mujoco 4.1.0, repo pins 1.0.34 / 3.3.6, not re-checked under the pins) |
| B load + conditioned prediction | one prediction runs | **PASS** (CPU, 5.8 s; repo's own loaders; action slots 0-1 live, masked slots exactly 0) |
| C1 memory | peak <= 7.5 GB, batch 1, AMP | **PASS**: 1.98 GB (1-step), 2.11 GB reserved (64-step free-run); 3.3 steps/s |
| C2 data | 64 + 64 episodes x 128 steps, fixed seeds | done (set A seeds 1000-1063, set B 2000-2063; compressed npz 0.17 GB each; raw uint8 would be 2.5 GB > the 2 GB stated) |
| C3 readout floor | every ball/cup position RMSE <= 0.25 std on set-B real frames | **PASS** for ridge (ball_x .031, ball_z .078, cup_x .053, cup_z .051) and MLP (.070, .088, .083, .088) |
| C4 competence | model >= 5% better than persistence and shuffled at h=8 and 32, bootstrap upper limit < 1 | **FAIL as run** (readout = MLP on raw predicted latents): vs persistence ratio 2.71 [2.34, 3.13] at h=8, 3.68 [3.18, 4.24] at h=32; vs shuffled 1.03 [0.89, 1.18], 0.97 [0.87, 1.08] |

## Why the C4 failure is not read as a model failure (implementation/measurement defect, labelled as such)
Diagnostic (stepC5_diagnostic.json, 8 set-B episodes): predicted latents have the same mean/std as encoder latents (0.788 vs 0.781); the decoded h=1 prediction has pixel MSE 0.0032 vs persistence 0.0025 and tokenizer reconstruction floor 0.0024 (h=8: 0.0043 vs 0.0031 vs 0.0025), so predictions are close to truth in pixels; yet the readout, trained and floor-tested only on ENCODED REAL frames (as the job specifies), gives position error 0.7-1.1 on predicted latents vs 0.004-0.016 on encoded true latents, already at h=1. The raw-latent readout does not transfer to generated latents. This is a defect of my readout design (the job text leaves it open how to read state from model rollouts), not evidence about the dynamics.

## Post-hoc variant (decided after seeing C4 fail and the diagnostic; NOT a replacement for C4; the coordinator decides how to read it)
Same free-runs (same seeds, contexts, actions, sampler), but each predicted latent is decoded, quantised to uint8, re-encoded with the tokenizer encoder as a real frame, then passed through the SAME readout (MLP, selected by set-A validation before any set-B result). Paired episode bootstrap, 64 episodes, 10,000 resamples:
| h | model / persistence | model / shuffled actions |
|---|---|---|
| 8 | 0.326 [0.288, 0.366] PASS | 0.593 [0.512, 0.687] PASS |
| 32 | 0.366 [0.303, 0.440] PASS | 0.546 [0.467, 0.635] PASS |
| 64 | 0.312 [0.263, 0.368] | 0.558 [0.482, 0.643] |
Mean position error (mean of ball and cup Euclidean x,z error; model / shuffled / persistence / readout floor): h=1 0.054 / 0.062 / 0.048 / 0.010; h=4 0.054 / 0.096 / 0.177 / 0.007; h=8 0.075 / 0.127 / 0.231 / 0.006; h=16 0.072 / 0.120 / 0.235 / 0.007; h=32 0.069 / 0.126 / 0.188 / 0.008; h=64 0.066 / 0.117 / 0.210 / 0.005. Under the job's own threshold this variant would be competent at h=8 and 32.

## What this does and does not show
- The released base model, driven by real actions from 4 real context frames, tracks the physical state far better than persistence or action-shuffled controls for 64 model steps (2.6 s of simulated time) when state is read through a decode/re-encode round trip. The error is roughly flat from h=8 to h=64 at about 0.065-0.075, about 10x the readout floor (0.005-0.008) and about 1.4x the h=1 error, so there is a large persistent error but no strong horizon growth in this setting. I have not examined why (random-policy actions; small workspace; saturation).
- Not shown: that this model drifts or hallucinates in the way relevant to our research question; the h=1 error being as large as persistence (0.054 vs 0.048) means one-step state accuracy is not better than persistence; the readout floor was measured on real frames only; the round-trip readout is one specific post-hoc choice; sampler settings follow the repo's interactive defaults (shortcut K=8, tau_init warm start 0.125 toward the previous latent, tau_ctx 0.01), which may affect long-horizon behavior and are a design choice to review (tau_init anchors each frame to the previous one).
- Decision rule (applied by the coordinator): literal C4 fail -> Dreamer-4 fallback; round-trip variant pass -> MMBench2 usable. I recommend the coordinator choose the readout design for the long-horizon prereg before using either result.

## Wall times, deviations, errors
- A+B (incl. venv, dm_control, 1.4 GB download, repo reading, script writing): about 1.4 h elapsed (job clock started 2026-12-07 21:53, step C started 23:16), and C1-C4 about 1.25 h (23:16-00:30), so A-C together are about 2.6 h, over the 90 min cap; diagnostic 3 min; post-hoc variant 30 min. Rendering is the data bottleneck (about 20 min per 64-episode set, 0.15 s/frame).
- Deviations: CUDA torch 2.4.1 (+cu121) reused from the DIAMOND venv via run_combo.sh instead of installing torch 2.8; data stored compressed; diagnostic and variant stages added after C4 (stepC.py stages diag, compete_rt).
- Errors: `ValueError: Domain 'cup' does not exist.` (wrong suite domain name, `ball_in_cup`); `FileNotFoundError .../results/pc/job6/stepB_result.json` (relative path, fixed). Vacuous `PASS_competent_h8_h32: true` at horizon 4 in a tiny test, fixed to report None when h<32 (tiny test outputs deleted).
