# Testbed notes (src/testbed.py)
Env: 2 bouncing Gaussian blobs, 24x24, 2 channels, ground-truth positions. Encoder: small CNN -> D=16. Context = 2 latents.
Predictor: one MLP x-predictor shared by all variants (mode det | diff | short).
- det  (A): direct regression next latent. JAM/LeWM-style *stand-in* (no action/language, no SIGReg; VICReg-like var/cov reg used for ALL models to prevent collapse -> deviation from JEDI which has no R1 term).
- diff (B): flow-matching x-prediction, Euler K=4. "JEDI-like" only in spirit: JEDI uses EDM preconditioning; here flow x-pred; random context switching (--switch) as in JEDI. NOT a faithful JEDI reproduction.
- short (C): DreamerV4-style shortcut forcing (x-pred, bootstrap, ramp weight 0.9*tau+0.1, K=4 sampling). Per-frame noise levels are NOT implemented: only a single context-noise fraction (--cn train range, --cn_eval at inference). The interpretation of DreamerV4's tau_ctx=0.1 as "10% noise" is UNVERIFIED (their tau=0 is full noise, which would mean 90% noise); ramp-weight placement also unverified against the PDF.
Target: sg(encoder(x_{t+1})), as in JEDI.

## Verified against the JEDI PDF (Downloads/wm/06 - JEDI ...pdf, arXiv 2605.13013v1 hyperparameter table)
Euler sampler, 3 steps; S_churn = 1 only for stochastic experiments; imagination horizon H = 15; conditioning L = 4 frames/actions; encoder LR scale 0.3; latent clamp tanh(z/3)*3; random switching between denoiser and encoder output as next-step conditioning ("balances near-horizon consistency with sufficient direct encoder supervision"). These match the earlier unverified summary. Consequence: JEDI's default sampler sits between our K=2 and K=4 rows (solver-bias regime for exact denoisers; deficit ~1-3% per step in our stochastic oracle testbed).
