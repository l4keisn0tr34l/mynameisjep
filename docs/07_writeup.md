# Short write-up (draft): where long-horizon consistency fails in few-step latent diffusion rollouts, and a cheap partial remedy
STATUS: diagnostic note, NOT an ICML-ready method. Toy testbeds; most experiments were run by Codex and not independently re-run by me (flagged). See docs/05_report.md for all numbers and caveats.

## 1. Setting
Bouncing-ball simulator; latent = exact ball positions (main results) or a learned 64x64 encoder (one seed). Predictors: deterministic MLP, flow-matching x-prediction (K Euler steps). JEDI hyperparameters checked against its PDF (Euler, 3 steps, horizon 15, context 4).

## 2. Findings (strongest evidence first)
F1. Deterministic neutral dynamics: free-run error ~ sigma*sqrt(H(H+1)(2H+1)/6) ~ H^1.5 (fits one-step sigma=0.0028 at h4/h8/h16; no bounces). Isotropic context noise erases velocity and hurts.
F2. Stochastic futures: a near-exact one-step flow sampler (K=64) still loses ~10% of speed by h24. The loss is carried (68%) by growth of a near-stopped tail (22% of steps <0.02 vs 1.7%); not wall clipping. Source = learned x-prediction error (the exact denoiser removes all slow draws), distributed across noise levels.
F3. JEDI's step count (Euler K=3) enlarges this to a 33-42% speed deficit (tau-grid dependent; our models are flow x-pred, not EDM).
F4. Random switching (JEDI) cuts the K=3 tail 48.5%->12.8% and deficit 42%->6.3% but overshoots at K=64, even with K=16-generated contexts (switching corrects via a learned, miscalibrated recovery).
F5. Partial remedy (own run): fine-tune with energy score through the K-step sampler + interior lower-tail penalty: K=3 tail 45%->14%, deficit 40%->14%, one-step inflow 2.4%->0.6%; K=64 tail 20%->14%, deficit 9%->-3% (high variance), CRPS +2.8% worse. Pre-registered gate NOT met (tail needed <2%). Uses a hand-coded support prior.

## 3. Negative / limiting results
Learned latents: slow-tail signature 1.7x vs 5x (1 seed) NOT transferred; probe-free kNN drift TRANSFERS (3.1x/3.3x on unseen seeds, pre-registered >=2x). Energy-score fine-tune (frozen encoder) FAILED to reduce drift on learned latents (4/4 comparisons worse) despite 6-8% better one-step latent CRPS. The drift persists (2.5-3.6x at K=3, h24, 4/4 seeds) when JEDI's tanh clamp is trained in the loop (Brief 15); post-hoc clamping hurts; the clamp worsens decoded position CRPS by 9-26%. Falsified earlier: latent collapse (rank stays high), noise-augmented context, shortcut forcing, TSF as stated, manifold projection as sufficient, longer context, speed-invariant projection, target-noise growth law. Pre-registered Markov prediction of the tail from one-step rates missed (10% vs 22%).

Skill check (Brief 16): all learned-latent variants are below climatology at h15 (latent skill -4 to -14%) and h24 (decoded CRPS 0.166-0.239 vs climatology ~0.16); one-step predicted displacements already carry 1.9-10.8x the reference normal-to-tangent fraction on true contexts (one-step off-manifold defect).

Switching on learned latents (Brief 17, JEDI-faithful: clamp, encoder LR 0.3x, L=4, 4 seeds): pre-registered fix criterion failed; drift +15-49%, latent skill -35 to -50 pts vs the no-switching baseline.

## 4. What would make this a paper
(i) the leak on learned latents at scale (real video / JEPA encoders), (ii) a support-prior-free fix (learn the support) meeting the gate at both K, (iii) novelty vs Tyche (2605.06916), Self-Forcing/DMD, energy-score training, JEDI switching. None done.
