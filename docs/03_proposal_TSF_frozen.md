# Frozen proposal (before TSF results): Temporal Shortcut Forcing (TSF)
Observation (measured, 3-seed grid in progress): in a bouncing-ball latent world model, teacher-forced one-step error is at the probe floor
but free-run error at h>=16 exceeds the predict-the-mean baseline; effective rank does not collapse. So the limit is exposure-bias / compounding
through a marginally stable (integrator-like, velocity from 2-frame context) latent transition, not contraction. Noise-augmented context and
JEDI-style random switching did not help at h=8..32 in this testbed.
Hypothesis: a horizon-conditioned latent predictor f(z_{t-s}, z_t; s, Delta)->z_{t+Delta}, trained with direct sg-encoder targets and a semigroup
self-consistency bootstrap f(.;2D) ~ f(f(.;D);D) (the DreamerV4 shortcut idea applied to *physical time* instead of diffusion time), then rolled out
coarse-to-fine with large Delta, reduces sequential Jacobian products from H to H/Delta and so lowers free-run error at the same compute budget or less.
Claim to test: error(h) with Delta=8 < error(h) with Delta=1 at h in {8,16,24,32}; consistency term helps vs direct-only (cons=0).
Risks: first jump has noisy velocity (context spacing 1); interior frames not generated in this version; may reduce to known multi-step/temporal-abstraction prediction.
