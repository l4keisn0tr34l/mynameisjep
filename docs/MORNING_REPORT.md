# MORNING REPORT, 2026-12-09 (latest; older overnight report below)
> **SCOPE AND TERMINOLOGY (added 2026-12-09, please read).** LeWM itself trains its encoder JOINTLY with its predictor (end to end, with the SIGReg regulariser); DINO-WM is the model whose encoder is fixed by design. In this repo the encoder is "frozen" only because WE took the released LeWM PushT checkpoint and held its encoder fixed while training and comparing prediction heads (a hardware/disk/quick-baseline compromise, decided 2026-12-07 in docs/08 and docs/codex/lewm_plan.md, never put to the user as a choice). Consequence: every main-study result below (docs/05 main study, docs/16) is a statement about the FROZEN-encoder setting. It is NOT a test of Arsh's actual idea (a JEPA whose encoder is trained jointly with a diffusion / shortcut-forcing predictor, as in JAM/LeWM); that test has not been run and is now the first priority. Plain-language account: docs/PLAIN_ENGLISH_EXPLAINER.md.

**1. Needs you first (storage, as promised):** the jointly-trained-encoder study (the obvious reviewer objection to a frozen encoder) needs about 30-40 GB freed on the PC's C: (45 GB free now) and the PC switched on. Measured: LeWM trains at B=64 on the 3060 Ti in 0.27 s/step (B=128 repo default needs >=16 GB). It is not started; I recommend deciding after PP step 2 in docs/DECISION_LOG.md section 3.
**2. Headline (all numbers in docs/05_report.md, frozen prereg docs/16, tag prereg16-frozen; test2 and fresh test3, 400 episodes each):**
- In the FROZEN-encoder setting (not Arsh's jointly trained set-up) one shortcut-forcing run did not win: it fails its non-degeneracy gates and loses to a plain 4-member deterministic ensemble by ~28% on the energy score of block position at h=15. Plain flow and a heteroscedastic Gaussian are also behind the ensemble. Caveat: this is one recipe, one seed, frozen encoder; not a proof about the class.
- Beating the base model is not evidence of capturing uncertainty: constant noise on the official model gets most of the generative advantage. The ensemble still beats that control by 18-27%.
- The ensemble's edge is state-dependent spread, not a better mean. Method arm PP (official model, 4 runs with noised context, no training) beats the constant-noise control by 14%/13% (test2/test3), recovers ~2/3 of the gap to the ensemble, and its spread tracks the simulator's sensitivity best (Spearman 0.51 vs 0.33-0.40). Caveats and prior-art status are in docs/05 and docs/13.
- Simulator facts: replay gate failed on test2 (3.41 px); error is heavy-tailed at contact onset; the irreducible fraction depends on the assumed noise (0.61/1.18/2.29 at x0.5/1/2).
**3. State:** nothing running; PC off (deliverables verified); everything committed and pushed. Single index of decisions: docs/DECISION_LOG.md. Plan: DECISION_LOG section 3. Handoff: docs/HANDOFF.md.
---
# Morning report (started 2026-12-08 ~10:30 UTC; updated as results land)
## State in one paragraph
Original objective unchanged: a novel, verified method for long-horizon consistency in latent diffusion/JEPA world models. This session re-assessed the strategy (Atari/DIAMOND/tracker route judged a poor testbed), ran the registered JOB_4b to a closed INCONCLUSIVE, tested an existing released latent world model (MMBench2) as a replacement testbed, and ran two cheap falsifiers on frozen LeWM PushT latents. No method has been found yet. Codex access is gone (token expired / model unavailable); everything below was done by me and the PC agent.
## Verdicts against registered criteria
1. JOB_4b (DIAMOND, Pong/Breakout v2/Boxing): INCONCLUSIVE (4/9 cells assessed, none positive; replace arm unassessable because K=3 vs K=20 object-level distances are ~0; Boxing not competent at object level). Not evidence of absence (CI half-widths 0.8-1.6).
2. JOB_6 (MMBench2 base on cup-catch): steps A,B,C1 PASS; C4 competence FAIL as run (readout trained on real latents does not transfer to generated latents) -> classified as measurement defect; Dreamer-4 fallback skipped (Amendment 1).
3. JOB_6b step 1 (PC): predicted latents are close to the encoder space (no scale/order mismatch); round-trip floor on TRUE latents is 0.04-0.057 (not the 0.005-0.01 raw floor) -> the earlier 'flat error ~0.07' is mostly pipeline floor. Steps 2-3 (competence above floor, drift gate at h=256) running; result pending.
4. Brief 38 (IDM residual, LeWM): AGENT-ONLY (weak); candidate A dead for block/contact error. The IDM mostly reads agent motion (same R^2 on block-moving and static steps), so it is blind to block error; agent steps stay action-consistent (residual 0.76->0.96 vs floor 0.77->0.88).
5. R1 (velocity sufficiency, LeWM): ambiguous (block-vel R^2 0.85, no gain from context over single frame; agent velocity benefits from context); velocity error NOT linked to block-error growth. 95% of squared block excess sits in anchors where the block moves early.
## What this means
Across frozen-LeWM diagnostics (docs/05_report.md): block (contact) dynamics errors, saturating, not predicted by off-support distance, velocity-probe error, or IDM residual, and not reduced by ensembles, flow head or K=5 BPTT. Clean Forcing/History Forcing (verified reads, docs/10) show published video-AR fixes that rely on a model-own 'clean-history' label; on deterministic LeWM that is close to our DET-R (weak null).
## Pending / next
- JOB_6b steps 2-3 (PC, ~1-1.5 h): decides MMBench2 vs LeWM-PushT as the long-horizon testbed (rule in docs/DECISION_TREE_2026-12-08.md).
- Then: bring the combined picture to the advisor before ranking method candidates.
## Needs the user
Nothing yet. (GPU rental not requested.)

## R2 (detr15 oracle bound): inconclusive, point estimate negative
15-step BPTT with true labels did not beat one-step detc (h15 block excess 25.1 vs 21.0; reduction -19.5%, CI [-76%, +12.7%]). No evidence that rollout-consistency training on frozen LeWM latents helps; the official model is better than all of our heads. Single seed, 10k updates.

**R2 caveat (supersedes the line above):** detr15 failed to beat the K=5 head even on its own latent objective (h15 MSE .334 vs .278), so it is under-trained and R2 says nothing about correctability. See docs/05_report.md.

## JOB_6b (PC): drift NOT established on MMBench2 cup-catch
Competent above floor, but G=1.66 [0.88, 3.25] fails the gate; error plateaus after h~32; readout fails round-trip acceptance so numbers are unconfirmed; reacher unassessable. MMBench2 is not a usable drift testbed with the current readout. LeWM PushT stays the testbed.

**JOB_6b correction:** the cup-catch gate is "unassessed" (readout fails round-trip acceptance), not "failed"; the earlier line "LeWM PushT stays the testbed" is withdrawn pending JOB_6c (readout refit on round-tripped frames, re-score existing predictions). Approximate quadrature G from saved means = 1.34 (<1.5). Dropping the diffusion side on this measurement would be a scope reduction.

## Exploratory lead (not pre-registered): error that matters lives in a small probe-defined subspace
Projected error |J e| (probe Jacobian at true latent) tracks decoded block excess far better than total latent error (partial Spearman .69-.77 vs .15-.35). At the head level neither total nor projected error explains why the K=5 head equals detc in decoded error (|e| 22% lower, |Je| 18% higher, decoded unchanged); the linearisation likely saturates at h15 error sizes. Anchor-level tracking is partly tautological (same probe); An independent MLP probe (seed 123) keeps partial(|Je| given |e|) at .69/.71/.66 (CI lower bounds >= .56); a linear ridge probe weakens it to .35/.31/.20. Contact-stratified control: holds within early-contact and static strata (.64-.73), so not the contact-difficulty effect repackaged; still correlational. Needs prior-art check (value-equivalence / decision-aware losses) and a pre-registered test.

## R3 (running overnight on laptop; prereg docs/11): does targeting the probe-relevant subspace during training lower decoded block error?
Arms a/b/c fine-tuned from the OFFICIAL predictor (K=5): latent MSE; + probe-relevant-direction loss; + its Jacobian linearisation. Uses state labels via a probe, so a positive result is NOT a label-free method. Scored with an independent readout; verdict rule fixed in advance. Result will be appended below when `results/r3_score.json` lands.

## JOB_6c (PC): valid cup-catch readout, drift still not established
G=1.63 [0.97, 2.94]; error plateaus after h~32 (flat to h=256); reacher unassessable. MMBench2 cup-catch shows saturation, not drift. Decision-tree outcome: no drift testbed from MMBench2 so far; LeWM PushT (block excess grows with horizon) remains the testbed where an effect is measurable.

## R3 result: no benefit (registered: inconclusive)
h15 block excess (independent readout): official 15.5, a 15.8, b (subspace loss) 16.2, c (Jacobian loss) 21.9; agent error worse for b/c. Reduction b vs a: -3% [-48%, +9%]. The subspace lead is not supported as a method premise; K=5 fine-tuning from official also gave nothing. Single lambda/seed. Frozen-latent training routes on LeWM PushT are null, but on mixed baselines: K=5 BPTT is null against the OFFICIAL model (R3 arm a 15.8 vs 15.5); the flow-head, ensemble and detr15 nulls were measured on weaker from-scratch heads.

## JOB_7 (PC): is PushT contact error unavoidable? Partly.
Simulator replay matches the data (1.1 px at h=15). Floor-sized state noise (2.5 px) grows ~4.5x by h=15 (11.4 px) and ~linearly in noise size; that is ~55% of the observed model error on early-contact anchors (rho 0.55; registered rule: intermediate). Reading: roughly half of the contact error is what tiny state uncertainty alone would cause, so distributional prediction (not only a better mean) is a legitimate target; the rest may be fixable model error. Sensitive to the noise scale chosen (26%-124% for 0.5x-2x).
