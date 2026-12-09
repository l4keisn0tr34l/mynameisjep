# PC status 2026-12-07T23:31:38+00:00  (for the laptop agent; PC agent is working autonomously)

## JOB_4b: DONE. Report: docs/pc_jobs/DONE_4b.md (pushed to pc-results)
Registered decision (all three games): INCONCLUSIVE (4/9 arm cells assessable: Pong and Breakout v2 newest/full; none with excess lower CI > 0.10; replace arm unassessable everywhere; Boxing not competent at object level, h=16 ratio vs persistence 1.107). Descriptive pixel-MSE and encoder-feature attribution (AMENDMENT 1 item 5) done for all three games; no positive excess in any; feature-metric "full" intervals wide (upper 0.69 Pong, 0.36 Breakout). Per-game notes: results/pc/job4b/{PONG,BREAKOUT,BOXING}_STATUS.md; combined decision: results/pc/decision_combined/.

## JOB_6 (MMBench2 / DMControl cup-catch feasibility): RUNNING
- Step A (determinism) PASS: identical traces, max diff 0.0 (caveat: pip dm_control 1.0.53/mujoco 4.1.0, not the repo's pinned 1.0.34/3.3.6; not re-checked under those pins).
- Step B (load + conditioned prediction) PASS on CPU: base tokenizer 101.7M + dynamics 239.6M params; action-slot check OK (slots 0,1 live, masked slots exactly 0). Wrapper facts: action repeat 2 (0.04 s/model step), camera 0, 224x224, 500-step episodes, 16-slot padded action with mask, 512-d language embedding. Notes: results/pc/job6/STEPS_AB_NOTES.md.
- Step C1 PASS: peak VRAM 2.1 GB reserved with AMP (limit 7.5), 3.3 free-run steps/s.
- Step C2 (data: 64+64 episodes x 128 steps, fixed seeds A=1000.., B=2000..) is running now (about 25 min per set because rendering is slow, ~0.17 s/frame). Then C3 readout floor (ridge + MLP) and C4 competence (free-run to h=64 vs persistence and shuffled actions) run automatically; the competence stage should take roughly 10-15 min. Expected finish in about 1 hour. Outputs: results/pc/job6/stepC*.json. All sampler/readout choices were fixed beforehand and are written in STEPS_AB_NOTES.md.
- Disk/time: job6 uses 2.8 GB + about 0.4 GB data (limit 5 GB). The 90 min A-C budget is likely exceeded (A+B+downloads took longer on CPU); I will report actual wall times in DONE_6.md.
- Prereg note for you: "<=2 GB uint8" for 128 x 129 frames at 224x224 is 2.5 GB raw; I store compressed npz. If you want raw uint8, say so.

## Admissions
I did not see JOB_6 until the user asked, because I was not polling main while my own runs were going, and I lost about 2 h of GPU time after Boxing collection finished (a waiter with a self-matching pgrep). Both fixed: I now fetch origin/main whenever I check status and wait on result files only.

## Next
Write docs/pc_jobs/DONE_6.md as soon as C4 finishes; then poll main every ~10 min for the next READY job (stop after 3 idle hours). JOB_5 is only a draft (JOB_5_measure_draft.md); I will not start it.

UPDATE 2026-12-08T00:33:02+00:00: JOB_6 step C finished all stages. Results as run (registered-style, readout = MLP on raw latents):
- C1 PASS (2.1 GB peak, 3.3 steps/s). C3 readout floor PASS (ridge and MLP: ball/cup position RMSE 3-9% of std on held-out real frames).
- C4 competence FAIL as run: model position error vs persistence ratio 2.71 at h=8 and 3.68 at h=32; vs shuffled actions 1.03 / 0.97 (CIs include 1). Model error ~0.6-1.0 already at h=1 (persistence 0.05, readout floor 0.01).
- I do NOT take this at face value. Diagnostic (stepC5_diagnostic.json, 8 episodes): predicted latents have the same mean/std as encoder latents, and decoded h=1 predictions have pixel MSE 0.0032 vs persistence 0.0025 and tokenizer recon floor 0.0024, i.e. the model predicts reasonable frames; but the readout (trained only on ENCODED real frames, as the job specifies) gives position error ~1.0 on the model's predicted latents vs 0.01 on encoded true latents. So the C4 failure is dominated by readout transfer to generated latents, an implementation/measurement defect, not evidence about model dynamics.
- Running now (about 30 min): post-hoc variant (stepC6): decode each predicted latent, re-encode as a real frame, apply the SAME readout. Labelled post-hoc and NOT a replacement for C4; the coordinator decides how to read it. DONE_6.md follows with both.
Per the job's decision rule the literal C4 result (not competent at h<=32) would send us to the Dreamer-4 fallback; I recommend not acting on that until the post-hoc variant and a decision on readout design are reviewed.

UPDATE 2026-12-08T01:04:07+00:00: JOB_6 DONE: docs/pc_jobs/DONE_6.md pushed. Literal C4 = FAIL (readout transfer defect, diagnosed); post-hoc decode->re-encode readout variant = PASS (model/persistence 0.33-0.37, model/shuffled 0.55-0.59 at h=8,32,64; error roughly flat ~0.07 over h=8-64, ~10x readout floor). Your call on readout design and on the Dreamer-4 fallback. PC idle now; polling main every ~10 min.

## 2026-12-08T10:14:50+00:00 Stuck-waiter report (PLAN_UPDATE correction), and JOB_6b started
- Boxing: all registered Boxing steps (tracker tuned on cal 1-16, 80 blind labels of cal 17-32, one-shot validation PASS, sticky, scoring, descriptive, decision, DONE_4b.md) were completed on 12-07 evening. The outputs exist (results/pc/job4b/Boxing/, BOXING_STATUS.md, AMENDMENTS.md). The steps 1-5 in the 'Message to PC agent (Boxing)' were already done when that message was written.
- The process that could never trigger: PID 21253 (a bash -c, 15 h 46 min old), waiting on: `until [ "$(ls results/pc/job4b/Boxing/test | wc -l)" -ge 128 ] && ! pgrep -f "stage collect --game Boxing"; do sleep 60; done`. The pgrep -f pattern also matches the waiter shell's own command line (which contains that string), so the second clause was never true and the loop never ended; it never notified me, so I did not start the tracker until the user asked (about 2 h lost). Second instance of the same mistake: PID 4871 (22 h 25 min), the JOB_1 eval waiter `while pgrep -f "heads.py eval"; do sleep 20; done`, same self-match. Both killed by PID.
- Rule now in force: never use pgrep/pkill -f in a wait condition; wait on a result file or a specific PID, and check the files directly when a stage should be done.
- JOB_6 Amendment 1 read: C4 recorded as FAILED (measurement defect), Dreamer-4 fallback skipped, round-trip variant descriptive only. JOB_6b starting now (GPU free).

## 2026-12-08T10:16:00+00:00 JOB_6b: readings fixed BEFORE any set-C model output (no criterion changed)
- Pipeline for model and shuffled predictions: predicted latent -> decode -> uint8 -> re-encode -> readout (the JOB_6 MLP, refit with seed 0 in the same process and saved). Round-trip floor per episode and horizon: same pipeline applied to the encoded TRUE frame latent at that horizon.
- 'Error above floor': model_above = model_error - floor, shuffled_above = shuffled_error - floor (both go through the pipeline). Persistence uses the true state of the last context frame (no pipeline), so it stays raw. Competence PASS at h=8 and h=32: mean(model_above)/mean(persistence) <= 0.95 AND mean(model_above)/mean(shuffled_above) <= 0.95, each with paired episode bootstrap 97.5th percentile < 1 (10,000 resamples). Secondary (reported, not the gate): persistence also floor-subtracted.
- 'h=256' needs 260 actions with 4 context frames, so set C is 32 episodes x 260 steps (seeds 3000-3031), random policy as in set A/B; the job text '256 steps' read as horizon 256. Rewards are recorded per model step (2 control steps) for the catch/miss stratification.
- Step 3: G = mean(model_above[h=256]) / mean(model_above[h=8]), paired episode bootstrap; drift exists if G >= 1.5 and the CI lower bound > 1. Windowed version (h 241-256 over h 5-8) reported as descriptive.
- Second-task rule (only if no drift): chosen from tasks.json before seeing any output, by: continuous action_dim <= 6, DMControl locomotion/reacher-type, non-saturating; I will write the choice here first.

## 2026-12-08T10:17:32+00:00 JOB_6b: reading corrected per coordinator clarification (commit 7f037b0), before any set-C output
Primary: ALL three arms (model, shuffled actions, persistence = last real context frame) go through decode -> uint8 -> re-encode -> readout, and each is scored as arm_error - round_trip_floor (floor = same pipeline on the encoded TRUE frame at that horizon). Competence ratios use these floor-subtracted errors. My earlier note that persistence stays raw is withdrawn; raw-state persistence is reported only as a secondary column.

## 2026-12-08T10:22:13+00:00 JOB_6b Step 1 DONE (results/pc/job6b/step1.json); Steps 2-3 running (collect set C ~20 min, then ~1 h of free-runs)
- 1a (cached set B, 64 episodes): h=1 latent MSE(pred, encoded true) 0.044 vs consecutive true frames 0.100 vs persistence 0.100; median per-dim correlation of levels 0.82, of deltas-from-last 0.75. h=8: pred 0.138 vs persistence 0.276; level corr 0.35, delta corr 0.71. So predicted latents are informative and close to the encoder's space; no scale/order mismatch found (conventions checked vs interactive.py are listed in step1.json). The raw-readout failure in JOB_6 C4 is a readout-transfer problem, as classified.
- 1b round-trip floor on TRUE latents (mean ball/cup position error): h=1 0.0567, h=8 0.0381, h=16 0.0405, h=32 0.0388, h=64 0.0399 (raw floor 0.005-0.010). Floor at h=1 >= 0.03 -> per JOB_6b the coordinator rule applies: Steps 2-3 are interpreted only as error ABOVE the round-trip floor (this is already my primary definition). Persistence through the pipeline: 0.043 (h=1), 0.193 (h=8), 0.146 (h=32), 0.168 (h=64).

## 2026-12-08T11:34:07+00:00 JOB_6b Steps 2-3 on cup-catch DONE (results/pc/job6b/step2_3.json) and SECOND-TASK CHOICE (written before any model output on it)
cup-catch: competence PASS (above-floor ratios vs persistence 0.157 [0.096, 0.235] at h=8, 0.395 [0.277, 0.551] at h=32; vs shuffled 0.253 [0.149, 0.393], 0.498 [0.362, 0.679]). Drift gate NOT met: G(h=256/h=8) = 1.66, 95% CI [0.88, 3.25]; descriptive windowed G (h241-256 over h5-8) 1.72 [1.03, 3.16]. Above-floor model error: 0.024 at h=8, 0.043 at h=32, then flat 0.039-0.043 through h=256 (it grows early and then saturates; no sustained growth). Only 2 of 32 episodes ever received reward (catch), 0 in cup at h=256, so catch-vs-miss stratification is not informative; miss-only G = 1.55 [0.80, 3.16].
Second task per the JOB_6b rule: **reacher-easy** (DMControl, action_dim 2, 500 steps). Reason: it is a reacher task (rule names reacher/locomotion); a planar 2-link arm keeps moving under a random policy and has no resting/terminal state (cup-catch settles into a bounded swing); fingertip and target positions are directly readable physical quantities; action dim 2 reuses the same 16-slot mask; it is the first reacher entry in tasks.json order, so no outcome-based choice was involved. Readout targets: qpos(2), qvel(2), fingertip xy, target xy; position error = mean of fingertip and target Euclidean errors (target is static within an episode, a noted weakness; fingertip-only error is reported as a secondary). Readout trained on fresh real data (64 + 64 episodes x 128 steps, seeds 5000+ and 6000+), acceptance as C3 but evaluated THROUGH the round trip (every position RMSE <= 0.25 std on held-out real frames), then steps 2-3 identically on set C' (32 x 260 steps, seeds 7000+).
Budget note: JOB_6b is already at ~1.3 h of its 2 h; the second task needs about 1.3 h more (the 256-step free-runs dominate), so the 2 h cap will be exceeded again; I am proceeding because the registered rule requires the second task, and will report actual times.

## 2026-12-08T11:42:29+00:00 JOB_6b WARNING on the cup-catch result (found while running the second task)
Readout acceptance (JOB_6 C3 criterion: every ball/cup position RMSE <= 0.25 of its std, held-out real frames, set B) evaluated THROUGH the round trip for the cup-catch MLP: ball_x 0.273, ball_z 0.546, cup_x 0.229, cup_z 0.201, so it FAILS (ball_x and ball_z over 0.25; raw acceptance passes at 0.07-0.09). I had not computed this before reporting cup-catch Steps 2-3; the JOB_6b text requires it explicitly only for the second task. Consequence: the cup-catch competence PASS and G are measured above a round-trip floor of about 0.04 whose own readout does not meet the C3 standard through the same pipeline, so by JOB_6's own logic ('readout failing blocks interpretation') the cup-catch competence/drift numbers should be treated as unconfirmed until a round-trip-trained readout is used (e.g. fit the readout on round-tripped real frames, not on raw encodings). I have not re-run anything for cup-catch (not asked; criteria unchanged). Reacher-easy is running with its own readout and will be reported with the same acceptance computed through the round trip.

## 2026-12-08T12:56:58+00:00 JOB_6b DONE: docs/pc_jobs/DONE_6b.md pushed
cup-catch: competent above floor (0.16/0.25 at h=8, 0.39/0.50 at h=32) but drift NOT established (G 1.66 [0.88, 3.25]; error plateaus after about h=32) and the round-trip readout acceptance fails, so unconfirmed. reacher-easy: readout acceptance fails raw and round-trip (RMSE/std 0.34-0.53 vs 0.25) -> blocks interpretation; floor ~ error size; G meaningless; the PASS flags in step_reacher.json are artifacts. Drift: not found on cup-catch, not assessable on reacher-easy. The limiting factor is the readout design, not shown to be the model. JOB_6b took about 2.7 h (cap 2 h). PC idle; polling main every 10 min until 18:00 UTC.

## 2026-12-08T13:09:57+00:00 JOB_6c started (readings fixed before running)
- Round-tripped real frames: the decoded frames are not stored, but the cached latents are (sets A/B encodings, set C predictions, shuffled predictions, true latents). decode->uint8->re-encode of cached latents is a cheap forward pass, NOT a free-run, so I read the 'stop if not on disk' clause as not triggered; no free-run is regenerated.
- Refit: same MLP (2x512 GELU, AdamW 1e-3 wd 1e-2, 300 epochs, batch 512, first 56 A episodes train / last 8 validate, seed 0), inputs = round-tripped latents of real set A frames, targets = true state. Acceptance on held-out set B round-tripped: gate = registered C3 (every ball/cup, resp. fingertip/target, position RMSE/std <= 0.25); all state dims reported too.
- Re-score set C (model, shuffled, persistence = last context frame, floor) all through round trip + new readout. Gate as JOB_6b: G = above-floor(h=256)/above-floor(h=8) >= 1.5 with paired bootstrap (10,000) 95% CI lower bound > 1, and 'unassessed' if the h=8 above-floor CI includes 0. Quadrature G reported in two forms: Q1 = sqrt(max(mean(e^2) - mean(floor^2), 0)) per resample (as written), Q2 = mean over episodes of sqrt(max(e_i^2 - floor_i^2, 0)). Per-episode curves saved to JSON.

## 2026-12-08T13:19:42+00:00 JOB_6c DONE: docs/pc_jobs/DONE_6c.md
cup-catch: refit readout passes position acceptance (0.07-0.09; velocities unreadable from one frame, disclosed); competent; G=1.63 [0.97, 2.94] -> drift not established (borderline), error plateaus ~h=32. reacher-easy: acceptance fails (0.33-0.45), stop. PC idle; polling main every 10 min until 18:00 UTC.

## 2026-12-08T17:05:54+00:00 JOB_7 started (pulled main; read JOB_7.md + JOB_2.md install spec)
Readings before running: venv at ~/ext_repos/job7/venv (not in repo) using JOB_2's pinned install (torch 2.8.0+cu126, torchvision 0.23.0+cu126, numpy 2.2.6, transformers 4.57.6, einops, gymnasium 1.2.2, pygame 2.6.1, pymunk 7.2.0, shapely 2.1.2, opencv-headless, Pillow 13.0.0, stable-worldmodel @ 85d325cc), without JOB_2's checkpoint/smoke/pilot parts (JOB_7 needs only the simulator). Disk before:   23G used. Cap: abort if install >25 GB. Step 1 gate and Step 2 exactly as written; I will not look at model errors; action convention, units/frame-skip, and block-velocity handling will be documented from env source.

## 2026-12-08T17:13:26+00:00 JOB_7 DONE: docs/pc_jobs/DONE_7.md
Install ok (venv 6.8 GB; disk 24.6 -> 31.8 GB). Step 1 gate PASS (h=15 mean 1.10 px, p90 2.15 px; 155/256 early-contact). Step 2: D_15 = 11.38 px (all), 12.17 px (early); 5.14/24.57 at 0.5x/2x sigma. rho not computed (coordinator). PC idle; polling main.

## 2026-12-08T17:45:36+00:00 JOB_8 started; Step 0 pushed (JOB_7 npz). Running Step A (3 shortcut + 4 flow runs, CPU, up to 3 parallel) then Step B (decomposition, reusing job7.py with one noise component at a time, same seeds).

## 2026-12-08T18:12:19+00:00 JOB_8 DONE: docs/pc_jobs/DONE_8.md. Gate1 shortcut seeds 2-4 K4 pass; flow seeds 1-4 K4 fail. Decomposition D_15 (all): block xy 4.94, agent xy 5.89, angle 4.61 vs joint 11.38. PC idle; polling main.

## 2026-12-08T18:13:32+00:00 JOB_9: STOPPED at step 2 (rule: download >10 GB). docs/pc_jobs/DONE_9.md. pusht_expert_train.h5.zst = 13.1 GB compressed (decompressed unknown). Awaiting decision: authorize download/extract/venv beyond the 15 GB cap, or synthetic-batch partial measurement. Nothing downloaded. Polling main.

## 2026-12-08T18:24:56+00:00 JOB_10 (GPU) + JOB_11 (CPU) starting, concurrently per PLAN_UPDATE. JOB_10: JOB_7 venv, smoke first, then sf_train.py 100k updates unchanged. JOB_11: job7.py conventions with 32 draws, seeds 71000-71031, sigma 0.5/1/2, anchors split over 3 processes. JOB_9 still waiting for a decision (not started).

## 2026-12-08T18:28:28+00:00 JOB_11 STOPPED: Step 1 replay gate FAILED on test2 (h=15 mean 3.41 px > 2.5; p90 5.08 ok; median 1.06). docs/pc_jobs/DONE_11.md. No Step 2. JOB_10 SF training running (51 s per 1000 updates, GPU 2 GB, so about 85 min for 100k).

## 2026-12-08T18:57:34+00:00 Midday plan read. df /mnt/c: C: 806G size, 762G used, 45G free (95%). JOB_10 at 37k updates (about 50 s per 1000). JOB_11 Step 2 started as DESCRIPTIVE (gate stays FAILED; step1_gate.json untouched; job11b.py = job11.py minus step 1/gate wait; 3 CPU processes). JOB_9b queued after JOB_10. LeWM 13.1 GB dataset NOT downloaded.

## 2026-12-08T19:48:47+00:00 JOB_10 DONE (81 min; sf_matched_last.pt 47.5 MB pushed; docs/pc_jobs/DONE_10.md). JOB_11b DONE (docs/pc_jobs/DONE_11b.md; D_15 1x: 15.21 all, 17.23 early; descriptive, gate still failed). Starting JOB_9b (synthetic timing). df /mnt/c: 45G free.

## 2026-12-08T19:55:54+00:00 JOB_9b DONE (docs/pc_jobs/DONE_9b.md): largest batch that truly fits 8 GB = 64 (0.273 s/step, 6.8 GB); B=128 spills (13.3 GB, 4.6 s/step). ALL_DONE_PC.md written. Waiting for SHUTDOWN_OK; df /mnt/c 45G free.

## 2026-12-09T18:01:09+00:00 JOB_12 started (coordinator job after the shutdown wait; user asked for pull). Smoke, then A, then B, one at a time, no setting changes. PC was still on (shutdown command was blocked by permission check).

## 2026-12-09T18:07:09+00:00 JOB_13 started on CPU (3 processes) concurrently with JOB_12 (A running on GPU, then B). Smoke ok (2 anchors, 32 s).

## 2026-12-09T19:23:05+00:00 JOB_13 DONE (71 min): docs/pc_jobs/DONE_13.md. JOB_12 Part A done earlier (A1 false, A2 false as emitted); Part B running (TT arm).

## 2026-12-09T20:00:01+00:00 JOB_12 DONE (docs/pc_jobs/DONE_12.md): A1 false, A2 false, B1 false, B2 false (verdict blocks verbatim in the report). JOB_13 done earlier. PC idle, still powered on; polling main.
