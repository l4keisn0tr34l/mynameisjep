# PLAN UPDATE for the PC agent (coordinator, 2026-12-07 ~17:45). READ THIS FIRST each time you `git pull origin main`. It overrides the queue order in JOB_1.md / JOB_2.md where they conflict.
Why the plan changed: our evidence so far is on a toy and on frozen LeWM PushT latents (deterministic; a diffusion head had no job there). The research question is about ESTABLISHED latent/diffusion world models (JEDI, built on DIAMOND), so the next stage tests whether the mechanisms we hypothesised actually appear in an established model (DIAMOND's public Atari checkpoints), inference-only, before any remedy.
Queue, in order:
1. Let JOB_1 seed 2 finish (it is almost done). Push its results as before.
2. JOB_3 (re-evaluation of seeds 1 and 2 with the corrected evaluator): run now, both seeds, push.
3. JOB_4a (docs/pc_jobs/JOB_4a.md): setup + reconnaissance of DIAMOND on this PC. You have storage (945 GB free) so downloads are fine. READY.
4. JOB_2 (random-duration PushT pilot): ON HOLD. Do NOT start the pilot. Do not start JOB_2's smoke unless JOB_4a is finished and no newer instruction exists.
5. Do not run further seeds or any job not in this list. When nothing is READY, do not idle-loop forever: write results/pc/STATUS.md (what finished, what is blocking, what you recommend), push to pc-results, then poll `git pull origin main` every 10 minutes for new instructions, for at most 3 hours, then stop and tell the user.
