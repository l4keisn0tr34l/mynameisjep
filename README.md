# Long-horizon consistency in latent (diffusion) world models: research log
Status: PARTIAL. No positive method yet; a set of falsified hypotheses and one live lead. Details: docs/05_report.md.

## One-paragraph state
In a toy bouncing-ball latent world model (JEPA-style encoder + predictor; deterministic, flow x-pred, DreamerV4-style shortcut variants), free-run error grows ~linearly with horizon and exceeds the mean-predictor level by 32 steps, with no latent collapse. Context noise, JEDI-style switching, shortcut forcing, temporal shortcut forcing, manifold projection and longer context did NOT fix it. Error at short/medium horizons tracks encoder precision relative to per-step motion (correlational). Live lead: errors-in-variables view of noisy latent targets, calibrated from replicated views (JAM is multi-view). Not yet validated on learned encoders; novelty unestablished.

## Key findings so far (see docs/05_report.md for numbers and caveats)
- Oracle test (exact positions, no encoder): a deterministic predictor still loses track; error follows the H^1.5 law of neutrally stable inertial dynamics (independent one-step velocity errors integrated twice; one fitted sigma matches h4/h8/h16). Wall bounces about double error at short horizons.
- Isotropic context noise HURTS (it erases velocity, which lives in small frame differences); residual parameterizations, manifold projection, longer context, speed-invariant projection did not help. Stride-8 chained prediction gave a modest 16-26% gain (prior-art overlap).
- Stochastic-future testbed with gated plan: docs/06_stochastic_gates.md (diffusion arm of the first run was invalid and is discarded).

## Map
- docs/00 plan & problem model; 01 testbed deviations; 03 frozen TSF proposal; 04 Codex review; 05 full report (all experiments, caveats)
- docs/codex/ : Codex literature + proposal (ideas.md), briefs, outputs
- src/testbed.py (baselines), tsf.py, manifold.py, ctxlen.py, codex_path_score.py; results/ raw JSON + summaries
- Repro: python3 -m venv venv; venv/bin/pip install torch numpy (CPU); venv/bin/python src/ctxlen.py --L 2 --seed 1 --steps 3000

## Caveats
Tiny CPU models, one toy domain, 3 seeds, probe floor ~ per-step motion limits diagnostics. JAM was not modified (code unreleased). Several paper details came from fetched summaries and are flagged unverified in docs/01.
