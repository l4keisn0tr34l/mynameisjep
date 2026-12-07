# Long-horizon consistency in latent (diffusion) world models: research log

**Status (2026-12-07, benchmark stage): no method claimed yet. The toy phase is FROZEN (Brief 18 competence gate failed). The work now runs on the official LeWM PushT checkpoint (frozen encoder) with a competent baseline. Full numbers, caveats and corrections: `docs/05_report.md` (end). Handoff: `docs/HANDOFF.md`; project rules: `CLAUDE.md`. Single-seed unless stated; most runs were executed by Codex or by me and are not independently replicated.**

## What is established on the competent benchmark (frozen official LeWM PushT latents, JPEG-reencoded mirror, 256 test anchors)
- Competent: free-running latent skill +82..+95% vs persistence through 15 model transitions (75 raw steps); a from-scratch head on the frozen latents reproduces it (G1). A strong MLP probe decodes pose to 5 px / 3 deg (the registered ridge probe gate FAILED as a capacity artefact; verdict kept).
- Error structure (inference-only, D1-D9): teacher-forced error flat, free-running MSE grows ~40x; 2-4x super-additive over independent injection, but SUB-additive relative to linear superposition of single-defect responses beyond h~8 (errors saturate); perturbations along local motion directions amplify ~linearly while isotropic ones contract; heavy-tailed across anchors; observation-scale perturbation ensembles do not reduce error; off-support drift 1.3-1.9x does not predict error.
- On PushT a diffusion head has no demonstrated job (G2: flow spread is <10% of the one-step error and below encoder noise); flow members drift ~2x more off-support than the deterministic head; K=5 BPTT rollout training did not beat a compute-matched control (G3 not met); apparent flow-vs-deterministic gains were ensemble averaging (an equal-size MC-dropout ensemble of the deterministic head is better).
- Linearized/adjoint-weighted losses are undermined (Jacobian reconstruction fails in the error tail; singleton defect responses overshoot at long horizon).
## Where it goes next
A benchmark with real conditional randomness is required for the diffusion thesis: random-duration PushT (pilot written, PC job `docs/pc_jobs/JOB_2.md`), then persistent-parameter variants; method tests (coherent vs independent noise, calibration vs drift) are being pre-registered. Seeds are replicated on a second machine (JOB_1/JOB_3).

## Honest limits
Single seed on the laptop (replication running), 256 test anchors from 32 episodes, mirror data JPEG-reencoded (not bit-exact; paper dataset size unexplained), several analyses by Codex not independently re-run, novelty not established for any method.

---
# (Frozen) toy phase log, kept for the record

**Status: PARTIAL. One mechanism result with real support; no new method yet.** Full numbers and caveats: `docs/05_report.md`. Everything here is on small CPU toy testbeds (exact-position latents or small learned encoders), 3 seeds, one toy domain. Transfer to learned latents / real data is untested. Most experiment write-ups were produced by Codex and are not independently re-run by me; the claims below are labelled accordingly.

## Claims with evidence (strongest first)
1. **Few-step diffusion rollouts leak into off-support, near-stopped states. SCOPE: exact-position latents only; in one learned-latent seed (64x64, joint encoder, Brief 12) the slow-tail signature was 1.7x the simulator, not the 5x required, so transfer is NOT shown.** (stochastic bouncing balls, exact-position latent, flow x-prediction; Codex briefs 5-6, `docs/codex/gate5.md`, `gate6.md`). At K=64, one-step statistics pass validation (mean speed within 0.2% of the simulator), yet h24 mean speed is ~10% low. 22.2% of rollout step-speeds fall below 0.02 vs 1.7% in the simulator (training speeds live in [0.02, 0.05]); the excess tail carries 68% of the deficit. Not wall clipping (deficit is as large in balls that never touch a wall) and not a one-step exposure bias on matched contexts (that test had a matching hole and is void; the tail analysis supersedes it).
2. **Step count matters a lot at JEDI's setting.** With Euler K=3 (JEDI's step count; verified in its PDF) on the same checkpoints, h24 speed deficit is 32.9% (CRPS 0.193); K=64 gives 10.1% (CRPS 0.133). Caveat: our models are flow-matching x-prediction, not JEDI's EDM-preconditioned denoiser. DIAMOND-style churn improved CRPS 17.9% but worsened speed deficit by 7.5pp.
3. **Solver vs network split at small K** (`gate3.md`): with an exact posterior-mean denoiser, Euler's one-step speed deficit is 5.0/3.2/0.56% at K=1/2/4, matching measured networks at K=1,2; at K=4-16 the trained network adds ~0.7pp. Few-step mean shrinkage itself has prior art.
4. **Deterministic oracle (exact positions): error follows the H^1.5 law** of neutrally stable inertial dynamics (independent one-step velocity errors integrated twice; one fitted sigma matches h4/h8/h16). Isotropic context noise HURTS (erases velocity, which lives in small frame differences). Residual parameterizations, manifold projection, longer context and speed-invariant projection did not help; stride-8 chained prediction gave a modest 16-26% gain (prior-art overlap).
5. **Own partial remedy (`src/gate13.py`, `results/g13_summary.txt`):** fine-tuning with an energy score through the K-step sampler plus an interior lower-tail penalty cuts the K=3 h24 tail 45%->14%, deficit 40%->14%, one-step slow inflow 2.4%->0.6% vs a same-length flow-loss control (3 seeds); K=64 tail 20%->14%, but CRPS +2.8% worse. Pre-registered gate (tail <2% etc.) NOT met; the tail penalty is a hand-coded support prior. Energy-score-only gave the best K=3 CRPS (0.1363 vs 0.1425 control) with no prior. Novelty vs Tyche / scoring-rule diffusion unverified.
6. **Learned latents:** JEDI-style switching failed the encoder probe gate in all 3 attempts (probe RMSE 0.0097-0.0154 vs 0.004 needed), consistent with JEDI's own remark that switching must balance near-horizon consistency with encoder supervision.
7. **Falsified in the first (learned-encoder) toy:** latent collapse, context noise / JEDI switching / shortcut forcing as improvements, temporal shortcut forcing as stated, target-noise as a growth law.

## Current state of the learned-latent question (latest; supersedes older lines above where they conflict)
- Probe-free off-support drift TRANSFERS to learned latents (pre-registered on unseen seeds 2-3: 3.1x and 3.3x real-latent kNN distance at K=3, h24); the speed slow-tail signature does NOT (1.7x vs 5x required).
- The energy-score fine-tune FAILED on learned latents (drift rose in 4/4 comparisons even though one-step latent CRPS improved 6-8%): better one-step calibration did not give better rollout consistency (one hyperparameter setting).
- The missing-clamp caveat is RESOLVED: with JEDI's tanh clamp trained inside the loop (Brief 15, 4 seeds, all pass the probe gate) h24 drift at K=3 is still 2.5-3.6x the real-latent reference (pre-registered >=2x met on every seed); the clamp lowers K=64 drift but worsens decoded position CRPS by 9-26%; post-hoc inference-only clamping (Brief 14) hurts and is not a faithful test.

- Brief 16 (skill + geometry; I did not re-run, but all 16 prior CRPS values reproduced): learned-latent rollouts have NO skill vs climatology at h15/h24 (latent skill -4% to -14% at h15 for all variants), so earlier learned-latent CRPS deltas are not quality differences. The one-step predicted displacement already has 1.9-10.8x the true normal-to-tangent fraction on TRUE contexts: a one-step off-manifold defect, compounded by self-feeding (normal fraction ~70% by step 24).
- My replication: Brief 15's V1 seed-2 K=3 h24 drift ratio reproduced exactly (3.4725) on the GPU.
- JEDI-fidelity audit of our learned-latent code (docs/01): no encoder LR 0.3x, context L=2 not 4, flow-matching MLP not EDM UNet; so S3's probe-gate failure is not evidence about JEDI itself.

- Brief 17 (JEDI-faithful switching on learned latents, 4 seeds, pre-registered): FAILED. Switching raised h15 K=3 drift by 15-49% and lowered latent skill vs climatology by 35-50 points, in contrast to the exact-position testbed where it helped at K=3. Our toy is not JEDI's setting (flow-matching MLP, not EDM UNet), so this is a negative result about the mechanism in our testbed, not about JEDI.

- **All learned-latent results above are PROVISIONAL**: the learned baseline has skill only up to ~h8 (K=3: +18-25% vs climatology) and crosses zero before h15; the learned flow is a generic MLP (no engineered inputs, unlike the exact-latent flow). Brief 18 tries to make it competent (gate: h15 skill >= +10% on 4 seeds) before re-asking drift / one-step-error geometry / switching. The 'off-manifold one-step defect' reading of Brief 16 is WITHDRAWN until the one-step error's normal fraction is compared with the 75% isotropic null.

## In flight / next
- Brief 7 result (`docs/codex/gate7.md`): pre-registered Markov prediction from true-context one-step rates MISSED (10.2% predicted vs 22.2% measured tail at h24). One-step defect is real (1.4% of K=64 draws in the slow bin vs 0/4822 in the simulator, mostly straight samples, so not mode interpolation at kicks), and drifted contexts have ~2x the inflow (feedback). Mechanism of the straight-draw leak is open.
- Brief 9: the straight-draw leak is learned x-prediction error (oracle denoiser clears all slow draws), distributed across tau (a one-window patch recovers only ~7% of them).
- Brief 8 (comparators): JEDI-style random switching cuts the K=3 h24 slow tail 48.5% -> 12.8% and speed deficit 42% -> 6% (3/3 seeds, CRPS slightly better), but overshoots at K=64; short self-rollout training is unstable at K=64. So switching is a real but sampler-step-specific remedy, not a general fix. No new method claimed.

## Map
- `docs/00_*` plan; `01` testbed notes (JEDI hyperparameters verified against the PDF); `03/04` frozen TSF proposal and its Codex novelty review; `05` full report; `06` gated stochastic plan; `docs/codex/` Codex briefs and write-ups.
- `src/` testbeds and experiments; `results/` raw JSON and summaries; `ckpt/` checkpoints (gitignored).
- Repro: `python3 -m venv venv && venv/bin/pip install torch numpy` (CPU). Example: `venv/bin/python src/oracle.py --seed 1 --steps 6000`.

## Honest limits
Tiny models, exact-position latents for the main mechanism result, one toy domain, 3 seeds, probe/diagnostic resolution issues in the learned-encoder toy, JAM never modified (code unreleased), several paper details originally taken from fetched summaries (flagged in `docs/01`). Novelty is NOT established for any method; the measured mechanism chain is the contribution so far.
