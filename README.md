# Long-horizon consistency in latent (diffusion) world models: research log
Status: PARTIAL. No positive method yet; a set of falsified hypotheses and one live lead. Details: docs/05_report.md.

## One-paragraph state
In a toy bouncing-ball latent world model (JEPA-style encoder + predictor; deterministic, flow x-pred, DreamerV4-style shortcut variants), free-run error grows ~linearly with horizon and exceeds the mean-predictor level by 32 steps, with no latent collapse. Context noise, JEDI-style switching, shortcut forcing, temporal shortcut forcing, manifold projection and longer context did NOT fix it. Error at short/medium horizons tracks encoder precision relative to per-step motion (correlational). Live lead: errors-in-variables view of noisy latent targets, calibrated from replicated views (JAM is multi-view). Not yet validated on learned encoders; novelty unestablished.

## Map
- docs/00 plan & problem model; 01 testbed deviations; 03 frozen TSF proposal; 04 Codex review; 05 full report (all experiments, caveats)
- docs/codex/ : Codex literature + proposal (ideas.md), briefs, outputs
- src/testbed.py (baselines), tsf.py, manifold.py, ctxlen.py, codex_path_score.py; results/ raw JSON + summaries
- Repro: python3 -m venv venv; venv/bin/pip install torch numpy (CPU); venv/bin/python src/ctxlen.py --L 2 --seed 1 --steps 3000

## Caveats
Tiny CPU models, one toy domain, 3 seeds, probe floor ~ per-step motion limits diagnostics. JAM was not modified (code unreleased). Several paper details came from fetched summaries and are flagged unverified in docs/01.
