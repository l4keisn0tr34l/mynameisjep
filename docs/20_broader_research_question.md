# Broader research question (2026-12-09, after Arsh: "think broader, these are small increments, expand the RQ, not the method")
Status: proposal for Arsh and the user; nothing run yet beyond what docs/05 and docs/19 report.

## The question
**Where does long-horizon prediction uncertainty in latent (JEPA) world models come from, and which kind of predictor, encoder training and inference does each source require?**
Shortcut forcing, ensembles, noised starting states and learned uncertainty become possible answers inside this question, not the paper itself.

## The math that organises it (one line, standard probability)
The future given what the model has seen is a mixture over what the true current state could be:
p(future | observations) = integral over states s of p(future | s) * p(s | observations).
So the spread of the prediction has two parts (law of total variance):
Var(future | obs) = E_s[ Var(future | s) ]  (the world's own randomness, given the exact state)  +  Var_s( E[future | s] )  (not knowing the state exactly, amplified by the dynamics).
Two further sources sit on top: hidden information the observations never contain (partial observability: p(s | obs) is wide for a structural reason), and the model's own errors (bias in E[future | s], compounding over the rollout).
Consequences that can be tested:
- A per-step generative predictor (diffusion, flow, shortcut forcing) is the natural tool for the FIRST term.
- Propagating starting-state uncertainty through the dynamics (ensembles, noised contexts, learned Sigma0) is the natural tool for the SECOND term.
- The encoder controls how wide p(s | obs) is in latent space, so whether the encoder is trained jointly changes the balance.
- A model that has only one of the two mechanisms should fail in a predictable way in an environment dominated by the other source.

## Hypotheses (each can fail)
H1. In near-deterministic contact tasks (PushT) the second term dominates: ensembles / starting-state propagation beat per-step generative predictors at equal compute. (Frozen-encoder evidence already points this way; the jointly trained test is Arsh's run.)
H2. When the world is genuinely random (same state, different outcomes), per-step generative predictors win, and only if the encoder keeps the randomness visible (joint training matters here).
H3. Under hidden information, neither mechanism is enough on its own; the model must carry uncertainty over time (memory / belief), and both simple mechanisms under-cover.
H4. Joint encoder training shifts uncertainty between the terms (it changes how sharply the encoder pins down the state), so frozen-encoder conclusions do not transfer automatically.

## How to test it (environments where we control each source)
Same simulator-referenced measurement as before, now one knob per source:
| Source | Knob | Environment |
|---|---|---|
| Starting-state uncertainty | small nudges to the simulator start state (already built: JOB_7/11) | PushT (and Cube: contact-rich, LeWM ships a checkpoint) |
| World randomness | inject known random pushes / action noise into the simulator during data collection and evaluation (stochastic PushT; was planned as JOB_2) | PushT-stochastic, the existing stochastic toy |
| Hidden information | occlude part of the image or remove frames from the context | PushT-occluded, Two-Room (LeWM ships a checkpoint) |
| Model error | fixed: compare to the exact simulator outcome distribution | all |
For each environment we can compute the two variance terms exactly in the simulator (re-run from the same state with fresh randomness for term 1; nudge the state for term 2), and ask which predictor class matches which term, with frozen and jointly trained encoders, at equal compute.

## What the paper would claim if it works
A source-of-uncertainty account of JEPA world models: a decomposition with simulator-measured ground truth, showing which predictor design is needed for which source, and why "make the predictor a diffusion model" helps in some settings and not others. Our current results (ensembles and noised starts beat generative heads on PushT) become one cell of that map instead of the headline.

## What it costs and what it needs
- Simulator work on PushT (randomness and occlusion knobs) on the PC, CPU-only: days.
- Training per environment per regime: frozen-encoder heads on our machines (hours each); jointly trained models on Arsh's GPUs (the expensive part).
- Prior-art check: the variance split itself is textbook; using it as an evaluation and design principle for JEPA world models with simulator ground truth is what must be checked (EpicWorldModel already studies partial observability with a stochastic JEPA; Flow-JEPA studies visual perturbations; weather forecasting separates initial-condition and model uncertainty).
- Risk: broad scope in six weeks. Minimum viable version for ICML: PushT with all four knobs + one second environment, frozen and jointly trained, three predictor classes.
