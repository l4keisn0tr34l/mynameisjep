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

---
# Update (autonomous follow-up, same session)

## Experiment 4: is the drift "departure from the data-latent manifold"? (src/manifold.py, results/manifold_summary.txt; det predictor, 3 seeds)
- MEASURED: yes, rollout latents leave the manifold: kNN distance to a bank of real latents is 0.82 (h=1) -> 2.6 (h=8) -> 3.1 (h=32) vs 0.77 for real held-out latents.
- But projecting back is NOT sufficient. Oracle kNN-snap (not a deployable method): pos-err h8/h16/h32 = 0.149/0.266/0.375 vs 0.180/0.335/0.394 unprocessed. A learned latent denoising autoencoder applied every step, blended 50/50 ("dae_half"): 0.120/0.237/0.365 (vs 0.180/0.335/0.394), a modest gain at h<=16, within noise at h=32 (sd 0.035).
- Conclusion: off-manifold drift is a SYMPTOM / contributor, not the dominant error. Most error is on-manifold (wrong position/velocity along the manifold). Projection-style fixes (incl. noise-augmented context, which acts similarly) have a ceiling here. Hypothesis "projection fixes long-horizon consistency": REFUTED as a sufficient fix in this testbed.

## Experiment 5: is velocity unobservable from a 2-frame latent context? (src/ctxlen.py, results/ctxlen_summary.txt)
- Free-run error grows ~linearly (~0.021/step) to h=16, comparable to per-step ball motion (~0.035), and the probe floor (~0.033-0.046) is similar to per-step motion.
- Test: context L in {2,4,8}. If velocity SNR were the bottleneck, longer context should help sharply. MEASURED: h32 = 0.360 / 0.426 (sd .11) / 0.363; h16 = 0.318 / 0.292 / 0.282. Essentially no benefit. Hypothesis REFUTED (in this setup).
- Important caveat on my own diagnostic: because the probe floor is about the size of one step of motion, the "teacher-forced error at the floor" test cannot resolve per-step predictor errors smaller than ~0.03. So "compounding, not model error" (Experiment 1 claim) is weaker than I stated: teacher-forced error is resolution-limited. A tighter-resolution testbed is needed.

## Where this leaves the research question (honest)
Hypotheses tested and not supported: contraction/collapse (rank stays high), context noise / switching / shortcut forcing as improvements (toy), temporal shortcut forcing, manifold projection as a sufficient fix, longer context. Remaining live candidate: limited encoder/measurement precision relative to per-step motion (probe floor ~ per-step displacement), making small one-step biases invisible in training loss yet linearly accumulating. Experiment 6 (4x longer training, floor check) is running; see results/ if finished.

## Experiment 6: encoder precision (src/ctxlen.py --steps 12000, L=2, 3 seeds; results/long_summary.txt)
4x longer training: probe floor 0.033 -> 0.021; free-run h8/h16/h32 = 0.104/0.214/0.331 vs 0.180/0.318/0.360 at 3000 steps. MEASURED: short/medium-horizon error falls roughly in proportion to the floor (h8 error ~ 5x floor in both), while h32 stays near the mean-predictor level (0.256 is exceeded). Consistent with "measurement/encoder precision relative to per-step motion sets the growth rate of error" (HYPOTHESIS, only correlational: training length changes other things too). It does not explain the h>=32 blow-up past the mean baseline.
Next discriminating test: vary precision independently (e.g. fixed encoder, add controlled latent noise to context; or scale motion per step at fixed encoder) and check error growth rate ~ noise/step-size.

## Experiment 7 (delegated to Codex gpt-6.2-sol, high effort): docs/codex/ideas.md, src/codex_path_score.py
Codex's literature review + proposal: calibrate the training target's measurement error from replicated views (JAM is multi-view) and score joint temporal contrasts of imagined paths via characteristic functions.
Pilot (SIMULATED noisy coordinates, NOT learned encoder latents): reproduces (script runs; I did not audit the metric). Calibrated score cuts joint-feature error ~99% vs uncorrected at noise ~1 step of motion, BUT a standard Gaussian measurement likelihood on the same grid is 8.6% better, and at 2x step noise a calibrated Gaussian wins. Codex's own verdict: supports "calibrate target noise" as a diagnostic; method novelty vs CharDiff, SFBD, Ferro corrected scores, Ambient Diffusion is NOT established; it needs learned embeddings + measured replica channel + full rollout + clean position RMS evaluation.
My reading: the useful takeaway is the errors-in-variables framing (latent target noise ~ one step of motion biases the learned dynamics), plus the idea of estimating that noise from multi-view/augmentation replicas. Still a hypothesis.

## Experiment 8 (Codex, docs/codex/exp8.md; src/codex_eiv.py; results/EIV_*.json; 36 runs, 3 seeds; I did not independently re-run)
H* (error growth set by latent target noise relative to step motion): NOT SUPPORTED as a general account. Injected target noise raises h8 error monotonically (0.180 -> 0.271 at s=0.4) but h16/h32 peak at s=0.2 and return to the clean level (0.360) at s=0.4. Averaging two augmented replicas gives a small, consistent h8 gain (about -0.027 at s=0, -0.017 to -0.006 at s>0), but hurts h16/h32 at the highest noise (+0.03). Net: target noise matters for short-horizon error; it does not explain the long-horizon blow-up. Experiment 6's precision correlation is therefore not evidence of a causal noise->growth law.

## Overall (end of session 1)
Falsified in the toy: collapse/contraction, context noise, JEDI switching, shortcut forcing, TSF, manifold projection (as sufficient), longer context, target-noise as the growth law. Remaining unexplained: why free-run error passes the mean-predictor level by h~16-32 (predictions leave the manifold AND stay wrong). Untried: stochastic/multimodal futures at bounces (deterministic predictor averages), richer state, planning-based metrics, real multi-view data.

# Session 1, part 2: oracle-state decomposition (the most informative results so far)
Setup: latent = EXACT ball positions (no encoder, no probe), 2-frame context, MLP predictor. Files: src/oracle.py, src/oracle_tsf.py, results/oracle*_summary.txt, results/ORA_*, ORB_*, ORC_*, OTSF_*. 3 seeds each. Decorrelated reference (independent random positions) = 0.33 per coordinate.

1. MEASURED: encoder is NOT the cause of long-horizon loss of track. Teacher-forced error 0.007, h1 0.002, but free-run 0.019 / 0.060 / 0.141 / 0.212 / 0.265 at h4/8/16/24/32. Bigger/longer model (512 wide, 20k steps): tf 0.0064, h8 .057, h16 .152, h32 .375 (no better; h32 at the decorrelation level). So error ~ 0.33 means "lost track" (not "worse than the mean": two independent positions give ~0.33-0.37, which my earlier 'worse than mean predictor' phrasing misread).
2. MEASURED + MODELED: H^{3/2} law. Error on samples with NO bounce in the horizon: h4 .014, h8 .040, h16 .109 (log-log slope ~1.5). Model: inertial dynamics is a Jordan block (J=[[2,-1],[1,0]]); a one-step error e becomes state error (e,e) and contributes (H-t+1)e at horizon H; independent shocks of std sigma give RMS = sigma*sqrt(H(H+1)(2H+1)/6). With ONE fitted sigma=0.0028 this predicts .015/.040/.108 at h4/8/16 vs measured .014/.040/.109. (ESTABLISHED as a standard fact for neutrally stable linear systems; the fit to the learned predictor is MEASURED. h1 measured 0.002 vs fitted sigma .0028: ~40% mismatch, so the fit is good but not exact.) Wall bounces roughly double error at h4-h8 (h8: .075 with a bounce vs .040 without) and are present in 52%/89%/99% of samples at h8/16/24.
3. MEASURED: isotropic context noise HURTS in the oracle (train ctx-noise 0.01: h8 .148 vs .060; 0.03: .184), because velocity information lives in the small difference between the two context frames (per-step motion ~0.03), so noise at that scale erases it. This explains why DreamerV4/DIAMOND-style context noise did not help in our toy. HYPOTHESIS: noise augmentation should be shaped to directions the predictor is insensitive to (not isotropic); untested.
4. MEASURED: parameterization (predict residual on last frame, or on constant-velocity extrapolation) does not help (h32 .260 / .295 vs .265). The error is not from approximating the linear extrapolation.
5. MEASURED (oracle only): coarse-stride chained prediction (temporal shortcut, direct targets only) at stride 8: h8/16/24/32 = .053/.104/.168/.222 vs dedicated stride-1 .060/.141/.212/.265 with 4 vs 32 sequential calls: ~16-26% lower at h16-h32 at 1/8 of the calls. A real but modest effect; the learned-latent TSF test earlier was confounded by encoder noise. My 'stride 1' row in the same multi-task model (.205 at h8) is NOT a fair baseline (stride (1,1) was 1/16 of its training mix); use the dedicated baseline above. Prior art overlap remains (docs/04).

## Implication (HYPOTHESIS to test next)
Open-loop error is governed by sigma_1 (one-step error in the integrated, velocity-like direction) amplified by the rollout's Jordan structure: RMS_H ~ sigma_1 * H^{3/2}/sqrt(3). Remedies must (a) cut sigma_1 in the amplified direction, (b) cut the number of compositions (coarse strides: measured modest gain), or (c) add a restoring force along invariants of the data (e.g. conserved speed/energy), turning the Jordan block into a stable-plus-neutral structure. (c) is the untested, potentially novel direction: learn conserved/slow quantities from data (e.g. from latent trajectories) and project onto them during rollout. Note this differs from LeHami (volume preservation) and from manifold projection (which we showed insufficient), as it constrains the *integrated* direction.

6. MEASURED (oracle, upper bound): projecting each step onto the KNOWN conserved quantity (per-ball speed) made rollouts WORSE: h8/h16/h24/h32 = .086/.192/.251/.266 vs unprojected .060/.141/.212/.265. Likely reasons (HYPOTHESES): (i) the simulator clips positions at walls so displacement is not exactly speed-preserving on bounce frames; (ii) the dominant error is velocity DIRECTION (perpendicular to motion), which a speed constraint cannot touch, and which integrates just like speed error. So direction (c) "restoring force along a single conserved scalar" is NOT supported; a restoring force on the full velocity vector would require knowing the path geometry (i.e. the dynamics), which is what is being learned. Next test would be an oracle angular-error decomposition to see which component dominates before building anything.
