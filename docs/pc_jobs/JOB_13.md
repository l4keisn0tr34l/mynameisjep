# JOB_13 (2026-12-09, coordinator): shadowing decomposition of world-model rollouts. CPU + simulator only; may run CONCURRENTLY with JOB_12 (GPU), as JOB_11 ran with JOB_10. Pre-registered here; do not change settings.
Question: how much of a world model's long-horizon error is 'shadowable', i.e. the trajectory is what the real simulator would do from a starting state the camera cannot tell apart from the true one (within 3 sigma, sigma = 2.5 px / 0.04 rad), and how much is a trajectory no indistinguishable start can produce (non-physical)?
## Setup
`git pull`; JOB_7 venv (simulator). Inputs in repo: docs/pc_jobs/job11_data/test2_episodes.npz (as JOB_11), docs/pc_jobs/job13_data/trajs.npz (400 test2 anchors x 13 decoded trajectories, made on the laptop by src/export_job13.py).
Smoke: `python -I -B -u src/job13.py 0 200` (2 anchors), check results/pc/job13/part0.npz appears, then delete it.
## Run
3 processes: `python -I -B -u src/job13.py P 3 > results/pc/job13/p{P}.log 2>&1` for P = 0, 1, 2; then `python -I -B -u src/job13.py summary > results/pc/job13/summary.log`. Expect ~45-60 min (1,024-point bank of starting perturbations + 30 local refinements per trajectory). Cap 3 h. Commit results/pc/job13/* (git add -f npz) and DONE_13.md with wall time and summary.json verbatim. No interpretation needed.
## Trajectories (rows)
O (official deterministic) | E4 members m0, m1 | SF1 samples | FM4 samples | PP samples (iso start noise) | SVUT sigma points +v1, -v1 | TRUE_LATENT (readout of the true future latents: readout floor) | TRUE_RW (true states + a random walk with the same mean h15 error as O: a NON-physical trajectory of equal size, negative control) | TRUE_STATE (the recorded states: simulator replay floor, added inside job13.py).
## Pre-registered predictions (descriptive; reported whichever way they go)
S1 The official model's error is mostly shadowable: its h=15 shadow residual is below 50% of its raw h=15 error (17.3 px on these anchors), and well below TRUE_RW's residual (equal raw error, non-physical).
S2 Per-step generative samples (SF1, FM4) are less shadowable than O, E4 and SVUT (higher h=15 residual at comparable raw error).
S3 SVUT and PP members, though far from the truth (raw h15 ~24-40 px), are largely shadowable (residual comparable to O's).
Validity: if TRUE_STATE's own residual is not clearly below every model row (the replay is known to be imperfect on test2: 3.41 px mean at h15), the job is uninformative and I will say so.
