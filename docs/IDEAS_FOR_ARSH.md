# Every idea so far, why it was pursued or dropped, and three options for the research question
Updated 2026-12-10. Self-contained. Setting unless stated: official LeWM PushT checkpoint, encoder frozen (a hardware compromise, now dropped: all future runs are end to end). Scores are energy scores (ES) of the predicted block position at 15 model steps (75 frames), in pixels; lower is better. Test sets are 400 fresh episodes each (test2/3/4), never used for training or tuning.

## Part 1. Ideas, in the order they came up

| # | Idea | What happened | Status and why |
|---|---|---|---|
| 1 | Shortcut-forcing (SF) predictor head on the frozen encoder (your original direction, frozen version) | SF1 17.6 vs official 18.2 (test2); one run; failed its own pre-registered sanity gates; samples drift away from real latents | Weak evidence either way; frozen setting is not your idea. Superseded by end-to-end runs |
| 2 | Flow head, Gaussian-spread head | 16.1 and 16.0; even constant output noise (15.4) beat them | Per-step generative heads did not help on the frozen encoder |
| 3 | 4-model deterministic ensemble (E4) | Best trained method: 12.6 (test2), 14.3 (test3), 13.1 (test4) | Strong baseline; kept |
| 4 | Perturb the starting latents with isotropic noise (PP) | 13.1 / 15.7 / 14.3; beats constant noise by 13% | Showed that spread at the START helps; led to 5 |
| 5 | SVUT: perturb the start only along the 2 directions the model is most sensitive to (Jacobian of the 15-step prediction, sigma points) | 11.2 on test4: beats PP by 22% [19, 24] and E4 by 14% [6, 22], one model, no training; same result with an independent readout (not an artefact) | Real result as a probability forecast. BUT its individual rollouts are the least physically possible of all methods (see 13). Borrowed from weather (singular/bred vectors) |
| 6 | Broader question: where does long-horizon uncertainty come from (start state, real randomness, hidden information, model error) | Framing only | Kept inside the fixed question (Part 2) |
| 7 | 'Generative present + deterministic future' | You called it a band-aid | Dropped: it is the latent-ODE model class (Rubanova et al. 2019), not new |
| 8 | 'Persistent vs fresh randomness' with a proof that one-step training cannot tell them apart | Proof wrong: by the chain rule a model conditioned on full history can, in principle | Withdrawn |
| 9 | 'The encoder is less precise where the future is fragile' | Tested: precision about the present (~3 px) is unrelated to fragility | Hypothesis failed |
| 10 | Exact breakdown of the 15-step error into each one-step mistake's effect | Model mistakes point into the directions the rollout amplifies (1.85x more harmful than equally sized mistakes from other states); 10% of mistakes cause 58% of the error but are 25% of the one-step loss; early mistakes cost 4.7x more | Solid measurement; motivated 11 and 12 |
| 11 | Train with each one-step mistake weighted by its long-horizon effect | Linearised version: wrong by 276% at long horizons. Exact version (PC, 2 seeds): +1.6% vs plain training (not significant), worse than ordinary rollout training (rollout training: +9.4% [0.9, 16.9]) | Dead. Ordinary rollout training wins |
| 12 | Diffusion-style per-step noise shaped along the sensitive directions | No better than plain per-step noise (-0.4% [-4.6, 3.4]); makes SVUT worse (-6%) | Dead. Useful spread enters at the start, not per step |
| 13 | 'Shadowing': split error into what physics would do from a start the camera cannot distinguish vs what physics cannot produce (simulator fits the start) | Plain model's rollouts are more physical than an equal-size random wobble (7.0 vs 11.5 px unexplained), but need starts ~7 px off; within 2.5 px only ~20% of the error is explained. SF samples less physical than the plain model; SVUT members least physical | Strong version failed. Kept as a measurement tool |
| 14 | Horizon-aware encoder: an encoder should spend precision where the dynamics amplify errors, and rollout training should teach it to (rate-distortion argument) | Untested (needs end-to-end runs) | Option C below; lower payoff after 13 |
| 15 | Errors carry memory beyond 3 frames (Mori-Zwanzig) | Errors persist over several steps (correlation 0.26 at lag 1), but longer history adds nothing (10.1% vs 10.3% explained) | Dropped; theory already published (Kim 2026, arXiv 2606.28751) |
| 16 | 'The encoder throws away randomness, so a generative predictor has nothing to model' | Not tested | Partly known (Littwin et al. 2024; VJEPA). One experiment inside Option A |
| 17 | Jump many steps at once with consistency to step-by-step prediction | Not tested | Dropped: MDN-VJEPA (2610.13956) already has this consistency term |
| 18 | Diffusion as a clean-up step that keeps rollouts realistic | Not tested | Dropped: PDE-Refiner (Lippe et al. 2023) |
| 19 | Carry a cloud of possible states forward with interacting particles | Not tested | Dropped: ProbDreamer, weather ensemble transformers |
| 20 | Contact-event-aware dynamics | Not tested | Dropped: PushT-specific |

Baseline check: properly fine-tuning the official predictor did not improve it (20.0 px either way), so it is a fair baseline.

## Part 2. Fixed research question (what we agreed to build on)
What limits the long-horizon consistency of end-to-end latent (JEPA) world models, how much does each limit contribute, and which part of the model (encoder, predictor, training objective, inference) has to change to remove it?
Candidate limits, each measured with the simulator: fragile physics; genuine randomness; hidden information; drift into unseen states; weak action grounding; encoder losing information. Plus: is each rollout physically possible at all.

## Part 3. Three ways to widen it (pick one)
Novelty was judged after reading the closest papers; some long papers were only partly read.

### Option A: Where should uncertainty live in a world model?
Q: In end-to-end JEPA world models, should uncertainty sit in the belief about the present (encoder), in each prediction step (diffusion / shortcut forcing), or in the weights (ensembles), and which choice fits which kind of world (fragile, random, partly hidden)?
Evidence: start spread beats per-step noise by 24%; shaped per-step noise adds nothing.
Closest work: PETS (Chua et al. 2018; state-based); PlaNet/Dreamer (stochastic vs deterministic latent paths); 'What uncertainties do we need for dynamical systems?' (2606.11988; pendulum only, no learned models); 'Your probabilistic JEPA is secretly an HMM' (2608.13621; theory, toy experiments); ProbDreamer (particle beliefs); 'World models with predictable long-horizon marginals' (2609.32657).
Novelty: medium. Known in concept; not answered for end-to-end image JEPA world models with simulator ground truth.

### Option B: Calibrated or physically realistic, and which does planning need?
Q: Proper scores reward a well-placed spread, but a planner uses individual predicted futures. Do the best-scoring world models produce futures physics cannot produce, and which property predicts planning success?
Evidence: SVUT scores best but its rollouts are the least physical (16-17 px unexplained vs 7 px for the plain model); the shortcut-forcing head is less physical than the plain model.
Closest work: driving world models measure per-sample realism (AutoWorld 2603.28963) and distribution realism (Orbis 2507.13162) separately; weather notes score-trained members can look unrealistic (CRPS-LAM 2510.09484); IMPLY (2609.12441) and MiraBench (2605.29360) check physical validity of single predictions; 2612.11367 separates realism metrics. Not found: physical realizability measured with a simulator together with calibration, and a test of which predicts planning.
Novelty: medium-high; the tension is our own finding.

### Option C: What should an end-to-end encoder see for long horizons?
Q: How do the prediction horizon and the fragility of the dynamics decide what, and how precisely, an end-to-end encoder represents, and does that explain long-horizon quality?
Closest work: H-JEPA (2610.06805; longer strides drop fast features, little effect on PushT); 'A control theory of predictability in latent world models' (2607.10362; rollout training helps PushT planning, encoder not analysed); 2611.30064 (Jacobian geometry at 5 steps).
Novelty: specific form not found; payoff lower after result 13.

## Part 4. What I would pick and why
Option B as the headline, with Option A inside it.
1. Most room: nobody found doing it, and the tension comes from our data.
2. It contains A: comparing calibrated vs realistic needs models with uncertainty in different places (start, per step, ensemble).
3. Shortcut forcing gets a fair role: not 'does it lower error' but 'are its samples realistic and does planning benefit'.
4. It ends in a usable answer: which property to optimise when planning with a world model.
Approach: LeWM trained end to end with uncertainty at the start, per step (shortcut forcing), in the weights (ensemble), and combined; worlds PushT, Two-Room, PushT with random pushes, PushT with occlusion; per model: calibration (energy score vs simulator), physical realizability (simulator start-fitting, validated in result 13), planning success; then which of calibration or realism predicts planning, across models, worlds and seeds; method only after the map is clear.
Main risk: if planning tracks calibration alone, the realism half becomes a side note (still a finding).

## Part 5. Risks (beyond the per-option risks above; compute and time are not treated as limits)
Novelty
- The area moves weekly: we found ~15 LeWM/JEPA world-model papers from 2026 alone. Any option can be scooped before submission. Mitigation: re-run the prior-art search every week; write the paper's novelty claims narrowly.
- Several long papers were only partly read (main text verbatim, appendices summarised). An overlap could hide in an appendix. Mitigation: full read of the 5 closest papers per chosen option before committing.
- SVUT's ancestry is weather (singular/bred vectors); reviewers may call it known. It should be a supporting result, not the contribution.
- Options A and B can read as 'analysis papers'. ICML reviewers often want a method or theory too. Mitigation: plan the method stage from the start, even if it comes last.
Validity of measurements
- Every score goes through a learned readout of block position (~3 px floor). End-to-end models each need their own readout, so readout quality can differ between models and bias comparisons. Mitigation: per-model readouts trained identically, readout error reported, true-latent floor per model.
- The simulator replay is imperfect on test2 (3.41 px mean at 15 steps, failed our gate), and the 'physically possible' check fits only 5 start numbers (agent xy, block xy, angle). Not velocity, friction or mass. It can over- or under-state realism. Mitigation: add velocity and friction to the fit; use test sets where the replay gate passes.
- Energy scores with 4 samples reward well-placed spread; conclusions may change with more samples. Mitigation: report M = 4, 16, 64.
- PushT expert data covers a narrow set of states, and LeWM plans only 5 steps ahead. Long-horizon quality may not matter for its planning success, which would blunt Option B. Mitigation: add tasks that need longer plans, report planning at several horizons.
- The official LeWM checkpoint may have trained on windows of our test episodes (its split is random by window). Mitigation: all end-to-end models retrained with our episode-level split.
- Episode ids in the dataset mirror we used vs the official h5 are not yet verified as the same episodes (step 0 in the run spec).
Execution
- End-to-end training with a generative predictor (shortcut forcing) has never been run with LeWM; it may collapse or be unstable. A failure could be an implementation defect, not a failed idea. Mitigation: pilots with stop rules, a deterministic baseline retrained with the same code, and a second implementation check before concluding.
- Results so far use 1-3 seeds; seed-to-seed variance in end-to-end training may be larger than the effects. Mitigation: 3+ seeds per arm, effects reported with seed-level intervals.
- Many arms x worlds x metrics invites cherry-picking. Mitigation: pre-register each stage's comparisons and pass/fail rules before running.
- Two Claude agents (ours and yours) will touch the same repository. Mitigation: separate results branches, one coordinator file, no edits to the other side's running jobs.
Our own process
- In this project I proposed several ideas that failed, and one argument that was wrong. Every key claim should get a second, independent check (you, or a fresh reviewer) before it goes in the paper.
Deadline
- The ICML 2027 dates (abstract 14 Jan, paper 22 Jan) came from a search summary and are not yet confirmed on the official site.
