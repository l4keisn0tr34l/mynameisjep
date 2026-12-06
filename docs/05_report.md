# Status: PARTIAL / INCONCLUSIVE. No ICML-grade method yet.

## What was asked
(1) Collaborator: make JAM's predictor diffusion dynamics like DreamerV4. (2) Find mechanisms limiting long-horizon consistency in latent diffusion/JEPA world models (JEDI) and a novel, efficient fix. (3) Push to GitHub.

## Established (from papers, read via fetched text; see caveats in docs/01)
- JEDI (2605.13013): encoder trained end-to-end through conditional denoising, sg(target), random switching of encoded/predicted context; theory is motivational; R1 regularizer not optimized; no long-horizon/drift analysis in the text read.
- DreamerV4 (2509.24527): shortcut forcing, x-prediction, per-frame noise levels, context corruption at inference to mitigate error accumulation.
- LeHami (2610.15267): argues unconstrained JEPA predictors contract the latent over rollouts; symplectic predictor as fix.
- Semigroup-JEPA (2609.10464), TAWM (2506.08441) confirmed to exist via search: composition/semigroup rollout consistency in JEPA, and step-size-conditioned latent dynamics.

## Measured (toy bouncing balls, CPU, 3000 steps, 3 seeds, position RMS via frozen-latent probe; mean-predictor = 0.256)
Table: results/summary.txt. Takeaways:
1. Compounding, not model error: teacher-forced one-step error is 0.03-0.12 (probe floor ~0.046) yet free-run error is 0.18-0.23 at h=8 and ~0.39-0.44 at h=32, WORSE than predicting the mean. Latent effective rank stays ~14-15/16 (no collapse), so in this testbed the failure is drift off the data manifold, not contraction (LeHami's mechanism was not the limiter here).
2. In this testbed, DreamerV4-style ingredients (shortcut forcing, context noise) and JEDI-style random switching did NOT improve h=16/32 error over plain deterministic or plain x-pred flow predictors; context noise/switching raised the teacher-forced error. Caveats: small MLP predictor, 2-frame context, my context-noise interpretation (10% noise) is unverified vs the DreamerV4 paper, no per-frame noise levels, single hyperparameter setting. This is NOT evidence against those methods at scale.
3. TSF (temporal shortcut forcing, hypothesis in docs/03): direct-only variant looked good on seed 1 (h32 0.259) but 3-seed mean is 0.435±0.277 (jump 8): no reliable gain. With the semigroup consistency loss, training diverged (values to inf): self-referential bootstrap without stabilization (EMA target, warmup, latent clamp) — an implementation failure, not a test of the idea.
Hypothesis TSF: NOT SUPPORTED. Plus an independent Codex review (docs/04) found it overlaps Deep-OSG, TAWM, Semigroup-JEPA, H-JEPA, TAP, KEYIN, Shortcut Models: NOVELTY NOT ESTABLISHED (links from the reviewer partly verified by search; Deep-OSG/H-JEPA/KEYIN ids unverified).

## Not done (honest)
- JAM itself was not modified: JAM code is not released; only the paper PDF was available. The DreamerV4-style predictor was built in the toy testbed only, not inside JAM's multi-view/language/action architecture.
- No planning evaluation, no velocity-probe, no matched-FLOP comparison, single toy domain, tiny models, 4GB GPU unused (CPU torch only because of disk).
- Mathematical analysis is a sketch: error <= eps * sum_j L^j (Jacobian product) plus Codex's remark that velocity-error gives H*dv position error regardless of stride.

## Highest-value next steps
1. Fix testbed confound: make state richer (velocity-probe), larger encoder, longer training; verify probe floor ~0.02.
2. Stabilize consistency (EMA target + warmup) and run Codex's single experiment: direct-H vs chained stride-8 (+/- consistency) vs rollout-trained stride-1 (Semigroup-JEPA-style), at matched FLOPs, with per-hop true-context reset to isolate local error.
3. Test "drift off-manifold" mechanism directly: measure distance of rollout latents to the data-latent manifold (kNN) and whether a projection/denoise step (cheap, from the diffusion predictor's own x-pred) removes it. This is the mechanism the data actually point to and is untested.
4. Only then claim novelty; search specifically for manifold-projection/denoising-in-rollout in JEPA world models.
