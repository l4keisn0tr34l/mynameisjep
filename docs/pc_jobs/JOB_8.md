# JOB_8 (2026-12-08, coordinator): toy Gate-1 replication + JOB_7 decomposition. Standing orders apply; one job at a time; do not improvise; report in DONE_8.md on pc-results.
## Step 0 (JOB_7 leftover, 1 min)
`git add -f results/pc/job7/*.npz` (step1_replay.npz, step2_D_sigma*.npz) and push. I need them for the pre-registered bootstrap CI.
## Step A: shortcut-forcing Gate 1 replication (CPU, uses the JOB_7 venv: torch+numpy only)
Script: src/shortcut_gate1.py (on main; read its docstring; do not edit it). Run, one at a time, single thread each (you may run up to 3 processes in parallel on CPU if the machine has cores free; GPU is not needed):
 `python -I -B src/shortcut_gate1.py SEED --steps 100000 --mode shortcut --pboot 0.25 > results/pc/job8/gate1_shortcut_seed{SEED}.json` for SEED in 2 3 4 (each ~10 min on my laptop; report your time).
 `python -I -B src/shortcut_gate1.py SEED --steps 20000 --mode flow > results/pc/job8/gate1_flow_seed{SEED}.json` for SEED in 1 2 3 4.
Do not change any setting. Report for each JSON: K4 and K1 speed_ratio / turn_ratio / spread_ratio, GATE1_K4_pass, and for flow K4 and K64. Summarise as a table in DONE_8.md. This is a pass/fail replication of a pre-registered gate (docs/14), not a tuning exercise.
## Step B: JOB_7 decomposition (descriptive, no verdict; reuse your job7.py, sigma_x=1.0, same 8 draws/seeds)
Re-run the perturbation with noise on ONE component at a time, other components unperturbed: (i) block xy only (sigma 2.5), (ii) agent xy only (sigma 2.5), (iii) block angle only (sigma 0.04). Save per-anchor D (npz, git add -f) and report mean D at h=5/10/15 for all and early-contact anchors. Purpose: which uncertainty the contact amplifies. Expected time minutes.
## Deliverable
docs/pc_jobs/DONE_8.md + results/pc/job8/ ; commit to pc-results (force-add npz/json). Cap 2 h. Then idle until the next order.
