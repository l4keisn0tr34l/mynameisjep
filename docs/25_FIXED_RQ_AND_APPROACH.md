# 25. FIXED research question and approach (2026-12-10). Frozen: do not change without the user and Arsh agreeing.
## Research question
What limits the long-horizon consistency of end-to-end latent (JEPA) world models, how much does each limit contribute, and which part of the model (encoder, predictor, training objective, inference) has to change to remove it?
(Contains the earlier 'where does long-horizon uncertainty come from' question, docs/20, as the uncertainty half.)
## Candidate limits (each measured, none assumed dominant)
L1 fragile physics: small uncertainty about the present amplified by the dynamics. Measure: simulator divergence from indistinguishable starts.
L2 genuine randomness of the world. Knob: stochastic PushT (random pushes).
L3 hidden information. Knob: occluded PushT.
L4 drift into states never seen in training (compounding error). Measure: distance of predicted latents to real latents along the rollout.
L5 weak action grounding: predictions not responding correctly to actions. Measure: change of the predicted future under action swaps vs the simulator's change.
L6 encoder losing needed information. Measure: probes of the present state; precision vs fragility.
Physical consistency of every rollout: shadowing residual (JOB_13 protocol).
## Approach
1. Measurement protocol (simulator ground truth) for L1-L6, built and checked on the official LeWM (laptop/PC).
2. Environments: PushT (contact, fragile), Two-Room (smooth), stochastic PushT, occluded PushT.
3. Models, all trained END TO END with the LeWM recipe (Arsh's GPUs): one-step vs rollout objectives; deterministic, ensemble, and generative (shortcut-forcing) predictors.
4. Map: how much of the long-horizon error each limit explains, per environment and model.
5. Method: target the dominant limits; each fix must reduce its own limit's share and long-horizon error on held-out episodes.
6. Rules: pre-register each step; held-out test sets; no change of criteria mid-run.
