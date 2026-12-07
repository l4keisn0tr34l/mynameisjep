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
