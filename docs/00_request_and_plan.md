# Request (verbatim summary)
Research question: what mechanisms limit long-horizon predictive consistency in latent diffusion world models
(JEPA-style, e.g. JEDI arXiv 2605.13013), and can a novel learning/inference method improve it while staying efficient?
Collaborator note: take JAM (joint-embedding predictive action model) and make the predictor diffusion dynamics like DreamerV4
(shortcut forcing, x-prediction, per-frame noise levels, context noise).

# Environment reality
4GB RTX 3050, ~6GB free disk, CPU-only torch installed. => procedural toy env, 64x64 or lower-dim, few-M-param models.
Claims must be labelled: ESTABLISHED (read in paper) / HYPOTHESIS / MEASURED (our experiment).

# Problem model (falsifiable, pre-method)
H1 Jacobian amplification: free-running error e_k ~ sum_j (prod J_i) eps_j; consistency limited by spectral radius of learned transition.
H2 Exposure bias: training context = encoder outputs of real frames; rollout context = own samples. Gap = free-run err - teacher-forced err.
H3 Trap: collapse/contraction (LeHami) makes latent MSE look good. Never evaluate by latent MSE vs own encoder alone.
    Evaluate with state probes + effective rank/variance along rollout.
H4 Diffusion sampling adds per-step variance; x-prediction (DreamerV4) vs v/eps changes high-frequency accumulation.

# Evaluation (fixed before method code)
Toy env with ground-truth state. Metrics: horizon-H probe state error (probe fit on real-frame latents), teacher-forced vs free-run gap,
latent effective rank & variance vs horizon.
Baselines: (A) deterministic JEPA predictor, (B) JEDI-style EDM denoiser w/ random context switching, (C) DreamerV4-style shortcut/x-pred + context noise.
Novelty must be checked by name vs: DIAMOND, GameNGen, Diffusion Forcing, Self-Forcing, Rolling Diffusion, History Guidance, LeHami, Sub-JEPA, FF-JEPA, MDN-VJEPA.
