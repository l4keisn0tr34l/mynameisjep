# HANDOFF (written because Codex access may end ~2026-12-08 end of day; everything must be resumable without it)
## Directives from the user (binding)
- Objective: a genuinely novel, mathematically justified, empirically verifiable method improving long-horizon predictive consistency of latent diffusion world models (JEDI/JAM/LeWM/DreamerV4 family) while preserving efficiency. Do NOT narrow it to fixing the bouncing-ball toy; do not prematurely commit to a method; distinguish verified findings from speculation; preserve negative results; require competent baselines and reproducible comparisons.
- Next major stage: an ESTABLISHED benchmark + competent architecture (LeWM official implementation/checkpoints, PushT). Separate failures of (i) representation learning, (ii) autoregressive dynamics prediction, (iii) diffusion sampling. Do not assume off-manifold drift/contraction is the fundamental limit.
- Hardware/storage are NOT research constraints: if a worthwhile experiment needs more, state the requirement and let the user decide. Local: RTX 3050 4GB, ~7GB free disk, 16 CPU cores, `venv` (CPU torch) and `venv_gpu` (CUDA torch).
- Git: leave existing commits untouched; no Co-Authored-By line, no session link, no Claude email in new commits. Push after every milestone (remote origin = l4keisn0tr34l/mynameisjep via ssh).
- Do not run sloppy experiments: write the acceptance criteria BEFORE running; do not change them after seeing results; known-answer check before every multi-seed launch; replicate a headline result yourself.
## Data and papers on disk (not in git)
- ~/Downloads/wm/: JEPA, V-JEPA, PlaNet, DreamerV3, ThinkJEPA, JEDI (06), dreamerv4.pdf, lehami2.pdf, pusht.zip (Diffusion Policy PushT, unpacked at data/pusht_raw/pusht/pusht_cchi_v7_replay.zarr, 32 MB; NOT LeWM's processed 13.1 GB set). JAM.pdf is in the repo root (gitignored).
## State of knowledge: see README.md (summary), docs/05_report.md (every experiment with caveats and corrections), docs/07_writeup.md (draft note), docs/01_testbed_notes.md (fidelity audit).
Key verified facts: JEDI = Euler 3 steps, H=15, L=4, encoder LR 0.3x, clamp tanh(z/3)*3, random switching (PDF-checked). Toy findings are NOT yet shown to hold on a competent architecture/benchmark. Learned-latent toy baseline has skill only to ~h8 (Brief 16); Brief 18 (competence gate) pending when this was written.
## Workflow that worked
Codex briefs in docs/codex/BRIEF*.md with pre-registered rules -> `codex exec --skip-git-repo-check -s workspace-write -m gpt-6.2-sol -c model_reasoning_effort=<low|medium|high> -o docs/codex/final_messageN.txt "Follow docs/codex/BRIEFN.md ..." < /dev/null` (stdin must be closed!). Opus advisor review before training and before declaring results. Without Codex: do web research via the web-fetch agent / WebSearch (extended mode) and run experiments yourself on `venv_gpu`.
## Shell gotchas on this machine
zsh: unmatched globs error (use bash -c), `ls` is aliased to lsd (use `command ls` / test -s), `grep` alias/binary files (use `command grep -a`), never `pkill -f` patterns that match your own shell, no blanket `pkill -x python`.

## State as of 2026-12-07 ~03:40 (benchmark stage; supersedes toy-first text above where it conflicts)
- Toy bouncing-ball investigation FROZEN (Brief 18 failed; do not tune). Benchmark = official LeWM PushT checkpoint (frozen) on the fracapuano/lewm-pusht Lance mirror (JPEG-reencoded; NOT bit-exact).
- Paths (outside git): checkpoint ~/ext_repos/lewm_pusht_ckpt/{weights.pt,config.json}; 96-episode slice cache ~/ext_repos/lewm_cache/gate21/ (README.md there has resume commands; manifest.json = seeded 48/16/32 split); training POOL ~/ext_repos/lewm_cache/pool/{manifest.json,chunk_*.npz} (2,000 episodes, 1,900 train / 100 val, built by src/cache_pool.py; resumable: rerun it; chunks skip if present); saved D1/D2 arrays ~/ext_repos/lewm_cache/diag_jac.npz; LeWM source ~/ext_repos/LeWorldModel (read-only).
- Run without Codex: `venv_gpu/bin/python -I -B -u src/codex_gate21.py analyze` (Brief 21 gate on the cache); my diagnostics: src/diag_lewm_jac.py (D1/D2), diag_lewm_ens.py (D3), diag_lewm_tests.py d4 d5 d6 d7 (D4-D7). Prereg: docs/11_prereg_lewm_jacobian.md. Results/report: docs/05_report.md (end). Advisor/Opus consulted twice this session; corrections logged.
- Next (pre-registered, queued): docs/codex/BRIEF23.md (matched heads: DET / DET+K5-BPTT / x-pred flow on frozen latents; aleatoric test G2). Launch when Codex window resets (~05:53; check ~/.codex/sessions/*/ rate_limits). If Codex is gone: implement src/heads.py yourself per BRIEF23 (the backbone is module.ARPredictor from ~/ext_repos/LeWorldModel/module.py).
- Key facts so far (see report): LeWM free-running error grows 40x in MSE over 15 transitions (teacher-forced flat), super-additive 2-4x over independent injection, error energy heavy-tailed; tangent-direction perturbations amplify ~linearly (A_15=4.2), isotropic ones contract (0.5); perturbation ensembles do not reduce error (inconclusive about aleatoric); off-manifold distance does NOT predict error; Gate-21 representation (ridge) probe FAILED as registered, forecast gates PASSED.

## SAVE POINT 2026-12-07 04:27 (user paused; laptop crashed twice during long GPU runs)
- DONE: pool cache complete (2,000 episodes); D1-D8 diagnostics recorded in docs/05_report.md; strong probe passes pose thresholds (agent 5.3 px, block 2.7 px, angle 3.9 deg).
- DONE: heads arm DET trained (30k updates, val one-step MSE 0.0095): ~/ext_repos/lewm_cache/heads/det.pt, det_last.pt. NOT YET: flow, detc, detr arms; G1 check of DET (free-running skill vs official, rule in docs/codex/BRIEF23.md); eval; aleatoric test.
- RESUME: `nohup src/run_heads.sh &` (resumable: skips finished arms; ~25 min per 30k-update arm, ~10 min per 10k). Run it as a background job and do NOT run other GPU jobs concurrently (concurrent GPU use + long foreground calls coincided with the crashes). Logs: results/heads_*.log. Results go to results/heads_main.json and results/heads_aleatoric.json.
- Codex window resets ~05:53 (weekly ~63% used). Brief 23 text is the spec; it can be used to have Codex independently replicate/verify src/heads.py arms.
- No registered experiment is currently running.

## PAUSED 2026-12-07 ~04:35 at user's request (resume in the morning)
- Nothing is running. Flow arm training was started and stopped at ~1-2k/30k updates (flow.pt is a partial best-val checkpoint; no flow_last.pt, so the resumable runner retrains it from scratch).
- Laptop hard-reset twice (03:55, 04:25) under combined GPU+CPU load, no kernel error logged (thermal/power/driver suspected, unproven). Run ONE GPU job at a time.
- Resume: `nohup src/run_heads.sh &` (skips det; trains flow 30k, detc 10k, detr 10k, then eval + aleatoric test per docs/codex/BRIEF23.md). Check G1 (DET competence) first. Codex window resets ~05:53 (access may end ~2026-12-08): use it to independently replicate/verify src/heads.py.
- Shell gotcha: never `pkill -f <script name>` from the tool shell (it kills the shell); kill by PID.

## STATE 2026-12-08 ~10:30 UTC (supersedes older state above)
- Codex is GONE (token expired / model unsupported); do everything with Claude + advisor + web-fetch agent. Brief 38 and R1 were run by me (src/idm_check.py, src/r1_velocity.py; unaudited).
- Read docs/MORNING_REPORT.md first, then docs/DECISION_TREE_2026-12-08.md. PC agent runs JOB_6b (pre-registered; docs/pc_jobs/JOB_6b.md); results on branch pc-results (results/pc/STATUS.md). PC standing orders: poll main every 10 min until 18:00 UTC.
- Laptop: one GPU job at a time; never `pkill -f` from the tool shell (kills the shell).
