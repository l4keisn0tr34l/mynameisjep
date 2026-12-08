# DONE_7: JOB_7 (PushT simulator replay gate + perturbation divergence), PC worker report
Artifacts: results/pc/job7/ (job7.py, probe_convention.py, step1_gate.json, step1_replay.npz, step2_D_sigma{0.5,1.0,2.0}.npz with per-anchor/draw/h D, step2_summary.json, install_versions.txt, logs). I did not read model errors and did not compute rho (coordinator's job).

## Step 0: install
Isolated venv ~/ext_repos/job7/venv, JOB_2's pinned install (torch 2.8.0+cu126, torchvision 0.23.0+cu126, numpy 2.2.6, transformers 4.57.6, gymnasium 1.2.2, pygame 2.6.1, pymunk 7.2.0, shapely 2.1.2, opencv-headless 4.12.0.88, Pillow 13.0.0, stable-worldmodel @ 85d325cc); `pip check` clean. JOB_2's checkpoint/smoke/pilot parts were not run (not needed). Disk used: 24.6 GB before -> 31.8 GB after (venv 6.8 GB; limit 25 GB). Headless rendering via SDL_VIDEODRIVER=dummy.

## Conventions found (env source + probe on 6 episodes, t in {10,30}, 30 steps)
- Action: env 'relative' mode; target = agent.pos + action*100 px, PD controller (k_p 100, k_v 20), 10 substeps of dt 0.01 per raw action. One raw action = one env.step.
- Alignment: action row t drives state row t -> t+1. Offset 0 gives mean block error 0.16/0.31/0.69/0.83 px at 5/15/25/30 steps; offsets +1 / -1 give 1.7-13 px.
- Reset: reset(options={'state': 7-vector}) sets agent pos+vel, block pos+angle, then runs ONE extra physics substep (agent drifts about 0.3 px). Block velocity cannot be set by reset and is not in the recorded state: **zero used** (no backward-difference estimate; JOB_7 said no alternative resets). Agent velocity = recorded. env seed 0 (no stochasticity in replay).
- Model step h = 5 raw steps: h=5,10,15 -> rows t+25,50,75.

## Step 1: replay fidelity (256 anchors, unperturbed): **PASS**
Block xy error (mean / median / p90, px):
| subset | h=5 | h=10 | h=15 |
|---|---|---|---|
| all (256) | 0.81 / 0.55 / 1.95 | 1.06 / 0.71 / 2.28 | 1.10 / 0.71 / 2.15 |
| early-contact (155, 60.5%) | 0.76 / 0.53 / 1.67 | 1.01 / 0.69 / 2.13 | 1.03 / 0.63 / 1.87 |
| late (101) | 0.89 / 0.64 / 2.18 | 1.15 / 0.85 / 2.59 | 1.20 / 1.12 / 2.46 |
Gate (h=15 mean <= 2.5 and p90 <= 8): PASS (1.10, 2.15). Early-contact count 155/256 = 60.5%, matching the frozen figure.

## Step 2: perturbation divergence D_h (mean over 8 draws, then over anchors; px)
Perturbation: independent Gaussian noise on agent xy and block xy (sigma_xy 2.5) and block angle (sigma 0.04 rad); seeds 70000-70007 combined with the anchor index via default_rng([seed, i]); agent velocity unperturbed; reference = unperturbed replay.
| sigma | subset | h=5 | h=10 | h=15 |
|---|---|---|---|---|
| 1x | all | 7.01 | 9.94 | 11.38 |
| 1x | early-contact | 7.92 | 10.49 | 12.17 |
| 0.5x | all | 3.28 | 4.58 | 5.14 |
| 0.5x | early-contact | 3.73 | 5.04 | 5.74 |
| 2x | all | 15.45 | 21.67 | 24.57 |
| 2x | early-contact | 18.21 | 24.29 | 27.25 |
D is roughly proportional to sigma (0.5x/1x/2x: 5.1/11.4/24.6 px at h=15, all anchors), i.e. near-linear amplification at these scales, about 4.5x of the injected 2.5 px per-coordinate noise at h=15 (the initial block-xy displacement itself is about 3.5 px).

## Time, deviations, errors
Wall time about 1 h incl. install (install ~10 min, Step 1 ~25 s, Step 2 ~90 s). No tracebacks. Deviations: none from JOB_7; the only judgment calls are the ones documented above (zero block velocity; offset-0 alignment; draw seeding scheme). Caveat as pre-stated: the env is an interventional counterfactual, not the data-generating process of the stored episodes.
