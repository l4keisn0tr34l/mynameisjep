# Long-horizon consistency in latent (diffusion) world models: research log

**Status: PARTIAL. One mechanism result with real support; no new method yet.** Full numbers and caveats: `docs/05_report.md`. Everything here is on small CPU toy testbeds (exact-position latents or small learned encoders), 3 seeds, one toy domain. Transfer to learned latents / real data is untested. Most experiment write-ups were produced by Codex and are not independently re-run by me; the claims below are labelled accordingly.

## Claims with evidence (strongest first)
1. **Few-step diffusion rollouts leak into off-support, near-stopped states** (stochastic bouncing balls, exact-position latent, flow x-prediction; Codex briefs 5-6, `docs/codex/gate5.md`, `gate6.md`). At K=64, one-step statistics pass validation (mean speed within 0.2% of the simulator), yet h24 mean speed is ~10% low. 22.2% of rollout step-speeds fall below 0.02 vs 1.7% in the simulator (training speeds live in [0.02, 0.05]); the excess tail carries 68% of the deficit. Not wall clipping (deficit is as large in balls that never touch a wall) and not a one-step exposure bias on matched contexts (that test had a matching hole and is void; the tail analysis supersedes it).
2. **Step count matters a lot at JEDI's setting.** With Euler K=3 (JEDI's step count; verified in its PDF) on the same checkpoints, h24 speed deficit is 32.9% (CRPS 0.193); K=64 gives 10.1% (CRPS 0.133). Caveat: our models are flow-matching x-prediction, not JEDI's EDM-preconditioned denoiser. DIAMOND-style churn improved CRPS 17.9% but worsened speed deficit by 7.5pp.
3. **Solver vs network split at small K** (`gate3.md`): with an exact posterior-mean denoiser, Euler's one-step speed deficit is 5.0/3.2/0.56% at K=1/2/4, matching measured networks at K=1,2; at K=4-16 the trained network adds ~0.7pp. Few-step mean shrinkage itself has prior art.
4. **Deterministic oracle (exact positions): error follows the H^1.5 law** of neutrally stable inertial dynamics (independent one-step velocity errors integrated twice; one fitted sigma matches h4/h8/h16). Isotropic context noise HURTS (erases velocity, which lives in small frame differences). Residual parameterizations, manifold projection, longer context and speed-invariant projection did not help; stride-8 chained prediction gave a modest 16-26% gain (prior-art overlap).
5. **Falsified in the first (learned-encoder) toy:** latent collapse, context noise / JEDI switching / shortcut forcing as improvements, temporal shortcut forcing as stated, target-noise as a growth law.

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
