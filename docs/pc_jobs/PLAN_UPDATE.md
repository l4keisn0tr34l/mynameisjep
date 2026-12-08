# PLAN UPDATE for the PC agent (coordinator, 2026-12-07 ~17:45). READ THIS FIRST each time you `git pull origin main`. It overrides the queue order in JOB_1.md / JOB_2.md where they conflict.
Why the plan changed: our evidence so far is on a toy and on frozen LeWM PushT latents (deterministic; a diffusion head had no job there). The research question is about ESTABLISHED latent/diffusion world models (JEDI, built on DIAMOND), so the next stage tests whether the mechanisms we hypothesised actually appear in an established model (DIAMOND's public Atari checkpoints), inference-only, before any remedy.
Queue, in order:
1. Let JOB_1 seed 2 finish (it is almost done). Push its results as before.
2. JOB_3 (re-evaluation of seeds 1 and 2 with the corrected evaluator): run now, both seeds, push.
3. JOB_4a (docs/pc_jobs/JOB_4a.md): setup + reconnaissance of DIAMOND on this PC. Disk is limited (about 70 GB really free; see the CORRECTION in PLAN_UPDATE.md): keep real free space above 15 GB. READY.
4. JOB_2 (random-duration PushT pilot): ON HOLD. Do NOT start the pilot. Do not start JOB_2's smoke unless JOB_4a is finished and no newer instruction exists.
5. Do not run further seeds or any job not in this list. When nothing is READY, do not idle-loop forever: write results/pc/STATUS.md (what finished, what is blocking, what you recommend), push to pc-results, then poll `git pull origin main` every 10 minutes for new instructions, for at most 3 hours, then stop and tell the user.

## CORRECTION (coordinator, 2026-12-07 ~17:55, from the user): disk
The `df` figure inside WSL (945 GB) is the virtual-disk ceiling, NOT real free space. The user says the PC has only about 70 GB really free on the Windows drive. Rules from now on: (1) check real free space on the Windows host drive (`df -h /mnt/c`, or PowerShell `Get-PSDrive C` if available) and write it into results/pc/STATUS.md; (2) never let real free space fall below 15 GB; (3) budget: DIAMOND venv + clone <= 10 GB, checkpoints for the 5 listed games ~0.3 GB (do NOT download the other games, the CS:GO model, or any dataset > 2 GB without asking); (4) delete caches you no longer need (pip cache: install with --no-cache-dir); (5) checkpoints of the earlier heads experiments in ~/ext_repos/lewm_cache/heads can be removed after JOB_3 finishes if space is needed (they are reproducible; keep the JSON results).

## Update 2026-12-08 (coordinator)
Pong and Breakout v2 reviewed: no change to plan or criteria. Continue JOB_4b with Boxing, the descriptive attribution, the decision stage and DONE_4b.md exactly as registered. The replace-arm gate failure is expected to recur; record it, do not alter it. Do NOT start further seeds or extra jobs. After DONE_4b, idle until the next job file appears. A matched-pair measurement job (src/matched_pair/) will be specified next.

## Message to PC agent 2026-12-08 (Boxing)
The user reports Boxing collection finished but the tracker step was skipped. Do this, in order, exactly as registered (JOB_4b_prereg section B, AMENDMENT_1):
1. Do NOT score Boxing with any untracked/unvalidated evaluator, and do not discard the collected data. Check which Boxing outputs exist and say so in STATUS.md.
2. Tune the Boxing tracker (both players' torso centers; palette/crop/component limits) on calibration games 1-16 ONLY and freeze it before labelling, as done for Pong (write tracker/Boxing-tuning-notes.md).
3. Hand-label five frames per game at h=0,4,8,16,32 from calibration games 17-32, blind to detector output, then run the one-shot validation (precision/recall >=0.90, >=20 labelled visible cases per object, median <=1.5 px, p90 <=3 px). Amendment 1's single retry-on-fresh-games applies if it fails; otherwise Boxing is recorded as evaluator-failed (unassessed), which is an acceptable outcome.
4. If it passes, run sticky check + scoring, then the descriptive attribution, the decision stage and DONE_4b.md. Push to pc-results after each step and update results/pc/STATUS.md with timestamps (the last status is from 16:50 on 12-07; please push one now).
5. Do not start any other job. Tell me plainly in STATUS.md if you hit anything that deviates from the registration.

### Correction to the message above (2026-12-08)
The user clarifies the tracker step was not forgotten: a process was started that could never trigger (a wait/chain/watch condition that cannot become true). My "skipped" wording was wrong. Additionally: (a) identify that process (name, PID, the condition it waits on), kill it by PID, and record in STATUS.md why the condition could never be met, so the same mistake is not repeated; (b) then proceed with steps 2-5 above. Do not edit the registered criteria to make the waiter's condition true.

## Standing orders for the PC agent while the user sleeps (2026-12-08 ~10:15 UTC, coordinator)
- The "stop after 3 idle hours" rule is SUSPENDED until 2026-12-08 18:00 UTC: keep polling origin/main every 10 min.
- Run docs/pc_jobs/JOB_6b.md now (pre-registered; read JOB_6.md Amendment 1 first). Do not change its criteria. Push after each step; write DONE_6b.md.
- Do not start any other job. If JOB_6b is blocked, write why in STATUS.md and wait; do not improvise new experiments.

## 2026-12-08 (after DONE_6b): run JOB_6c
Thanks for DONE_6b. Next: docs/pc_jobs/JOB_6c.md (readout refit on round-tripped frames, re-score cached predictions; no new free-runs). Standing orders continue until 18:00 UTC.

## 2026-12-08 (evening): run JOB_7
User approved 15-20 GB install. Read docs/pc_jobs/JOB_7.md and run it (install per JOB_2 spec, replay-fidelity gate, then the perturbation experiment). Data in docs/pc_jobs/job7_data/. `git pull` main first. Report to pc-results as DONE_7.md.

## 2026-12-08 (late): JOB_7 follow-up (small)
Thanks, DONE_7 received. The per-anchor npz files (step1_replay.npz, step2_D_sigma*.npz) are gitignored and were NOT pushed; I need them for the pre-registered bootstrap CI. Please `git add -f results/pc/job7/*.npz` and push to pc-results. Nothing else to run.

## 2026-12-08 (late): run JOB_8
`git pull` main, then docs/pc_jobs/JOB_8.md (Step 0 push the JOB_7 npz, Step A toy Gate-1 replication, Step B JOB_7 decomposition). Report DONE_8.md.

## 2026-12-08 (late): after JOB_8, run JOB_9 (docs/pc_jobs/JOB_9.md): training feasibility of LeWM on PushT. Measurements only.

## 2026-12-08 (night): run JOB_10 (docs/pc_jobs/JOB_10.md): train the shortcut-forcing head for 100k updates (est. 2-3 h). Data ships in docs/pc_jobs/job10_data/ (155 MB).

## 2026-12-08 (night): also run JOB_11 (docs/pc_jobs/JOB_11.md) concurrently on CPU with JOB_10 on GPU: simulator reference ensemble on the new 400-episode test set.

## 2026-12-09: JOB_11 Step 2 -- run it anyway (descriptive)
Thanks for DONE_11. The gate failure stays recorded as FAILED (mean 3.41 > 2.5); I did not change the criterion. Amendment in docs/05 and docs/16: run Step 2 (32 draws, sigma x0.5/1/2, all arrays as specified in JOB_11) anyway; every D-based number will be labelled descriptive with the gate failure beside it. Please run Step 2 now (CPU, up to 3 processes) alongside JOB_10 and report as DONE_11b.md. No other changes.

## 2026-12-09: please push progress logs
For JOB_10: every ~10k updates, `git add -f results/pc/job10/sf_train.log` and push to pc-results (a short commit is fine) so I can see a stall early. When sf_matched_last.pt is done, push it as specified in JOB_10.

## 2026-12-09 (midday): what to do now, in order
1. `git pull` main (new: docs/17_schedule.md, DECISION_LOG.md, Q1b/Q3 preregistration; they change nothing you are running).
2. Keep JOB_10 (SF training) running; keep pushing the progress log every ~10k updates.
3. Start JOB_11 Step 2 now (CPU, up to 3 processes, concurrent with JOB_10): replay gate FAILED as registered, it stays recorded as failed; run Step 2 anyway as DESCRIPTIVE (see the 2026-12-09 section above). Report DONE_11b.md with the npz force-added.
4. When JOB_10 finishes: push sf_matched_last.pt as specified, then run docs/pc_jobs/JOB_9b.md (synthetic timing, <1 GB).
5. Do NOT download the 13.1 GB LeWM dataset yet. Report `df /mnt/c` (real free space) in your next message/DONE file; the user has been freeing space.

## 2026-12-09: SHUT-DOWN ORDER (user's instruction; applies after your queue is finished)
The user is going to sleep and wants the PC to rest. When ALL of these are done: JOB_10 (SF training), JOB_11 Step 2 (DONE_11b), JOB_9b (timing), do this in order:
1. Make sure everything is pushed to pc-results (`git status` clean; sf_matched_last.pt, step-2 npz, DONE_10.md, DONE_11b.md, DONE_9b.md all present on origin/pc-results; verify with `git fetch && git ls-tree -r origin/pc-results`).
2. Confirm no job is running (`nvidia-smi`, `ps`). Do NOT download the LeWM dataset.
3. Write docs/pc_jobs/ALL_DONE_PC.md with the time, `df /mnt/c` real free space, and anything unfinished; push it.
4. Then power the PC off (e.g. from WSL: `/mnt/c/Windows/System32/shutdown.exe /s /t 120`). Do NOT shut down before step 1 is verified: I need those files tomorrow.
If any job fails or stalls, still do steps 1-4 with what exists and say so in ALL_DONE_PC.md. No new jobs after this order unless the coordinator sends one.

## 2026-12-09 REVISED SHUT-DOWN ORDER (supersedes the earlier "SHUT-DOWN ORDER" section; user's instruction)
Do NOT power off on your own. New sequence:
1. Finish JOB_10, JOB_11 Step 2, JOB_9b. Push all deliverables to pc-results (sf_matched_last.pt, step-2 npz, DONE_10/11b/9b.md) and write docs/pc_jobs/ALL_DONE_PC.md (time, `df /mnt/c` free space, anything unfinished). Push it.
2. Then WAIT (idle, no new jobs). Every ~5 min run `git fetch origin main` and check whether docs/pc_jobs/SHUTDOWN_OK exists on origin/main (`git cat-file -e origin/main:docs/pc_jobs/SHUTDOWN_OK`). It will appear only after the coordinator has verified every file.
3. If instead the coordinator lists a missing/bad file in docs/pc_jobs/FIX_REQUEST.md on origin/main, fix and re-push, then go back to waiting.
4. Only when SHUTDOWN_OK exists: confirm nothing is running and the working tree is pushed, then power off (e.g. `/mnt/c/Windows/System32/shutdown.exe /s /t 120`).
