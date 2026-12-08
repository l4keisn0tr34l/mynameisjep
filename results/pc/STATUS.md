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
