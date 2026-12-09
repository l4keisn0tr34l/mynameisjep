# Handover: jointly trained JEPA world model, deterministic vs shortcut-forcing predictor (PushT / LeWM)
Date: 2026-12-09. Self-contained: you do not need repo access to read this. The "Prompt for your Claude" section (Part 6) can be pasted as the first message of the Claude session; it assumes the repo (private GitHub repo `mynameisjep`) is shared with you, which is our decision to make.

## 1. Where we are, in short
- Goal: find what limits long-horizon consistency of latent diffusion/JEPA world models and a method that improves it without losing efficiency. Your direction: a JAM/LeWM-style JEPA with a Dreamer-4-style shortcut-forcing diffusion predictor.
- One correction first. LeWM trains its encoder jointly with its predictor (loss = MSE on the next latent + 0.09 SIGReg; you were right). Our experiments so far used the released LeWM PushT checkpoint with its encoder **held fixed by us**, as a hardware/disk compromise (small laptop GPU and disk, 13.1 GB dataset). So everything measured so far is a FROZEN-encoder result and does not test your idea. The jointly trained test has not been run; it is the next experiment and is what you offered to run.

## 2. What we found on the frozen official LeWM PushT encoder
Evaluation: 400 fresh held-out episodes (3,139 anchors) plus a second 400-episode set; score = energy score of decoded block position at 15 model steps (75 real frames), in pixels, lower better; pre-registered, fair estimator, paired bootstrap over episodes. test2 / test3:
| Arm | test2 | test3 |
|---|---|---|
| Official LeWM predictor (deterministic) | 18.2 | 21.3 |
| Official + constant random noise (control) | 15.4 | 18.0 |
| Flow head, 4 steps | 16.1 | 17.9 |
| Heteroscedastic Gaussian head | 16.0 | n/a |
| Shortcut forcing, 1 step | 17.6 | 20.1 |
| 4-member deterministic ensemble (same compute as 4 samples) | 12.6 | 14.3 |
| Official + noised context, 4 runs, no training ("PP") | 13.1 | 15.7 |
- The ensemble beats everything, including the constant-noise control by 18-27% (three independent member sets). Constant noise alone beats the flow, spread and shortcut heads: beating a point forecast on a spread-rewarding score proves nothing without that control.
- The shortcut head ran once (one seed), failed its own competence gates (one-step error 20% worse than the official model, off the real-latent distribution at 1 step, under-spread at 4 steps) and lost to the ensemble by ~28%. Weak evidence about shortcut forcing; its validation error rose 0.047 to 0.12 and recovered to 0.067, so a recipe problem is plausible. On the toy world the same shortcut sampler passed its one-step test on 5/5 seeds where plain flow failed 4/4.
- PP recovers about two-thirds of the gap between constant noise and the ensemble with no training, and its spread tracks the simulator's sensitivity best (Spearman 0.51 vs 0.33-0.40 for trained spreads; test2 only; descriptive).
- Simulator facts (PushT physics replay): contact amplifies small uncertainty about 4.5x by 15 steps; our replay gate failed on test2 (3.4 px vs 2.5 px limit), so simulator-based numbers are descriptive. The "irreducible fraction" depends on the assumed noise size (0.61 / 1.18 / 2.29 at half / one / twice the floor-scale noise), so no single value is claimed.
- Earlier on frozen LeWM: rollout training, flow head, ensembles of weaker heads, a subspace loss, a velocity/IDM check all gave no gain over the official model; several of those tests were small and inconclusive. Toy-phase findings did not transfer to learned latents.
- Possible leak (unverified): the official LeWM may have trained on windows from our test episodes (its train/val split is random by window).

## 3. Comparison with JAM (arXiv 2612.10944; checked against the PDF)
| | JAM | LeWM | Ours (planned) |
|---|---|---|---|
| Task / data | multi-view robot control with language: LIBERO 98.4%, RoboTwin 2.0 84.64% | PushT, planning | PushT stand-in; JAM's set-up is not replicable (code unreleased) |
| Encoder | DINOv3 ViT-S, frozen 1,000 updates then last 8 blocks adapt; frozen backbone costs 4.5 points (93.9 vs 98.4) | ViT-tiny trained from scratch, jointly | jointly trained, LeWM recipe |
| Predictor | shared causal transformer, average latent velocity, MSE, one pass; plus an action head | autoregressive transformer, MSE next latent | D-joint (LeWM's) vs SF-joint (shortcut forcing) |
| Regularisers | subspace VISReg + motion alignment | SIGReg | SIGReg |
| Uncertainty | none; no diffusion, no Dreamer 4 | none | the generative, ensemble and noise arms are the point |
| Stated limits | near-contact response to nearby controls weakly constrained; sparse off-nominal coverage; multi-step rollouts future work | | we measure long-horizon rollouts near contact |

## 4. Scope of novelty (what is not novel first)
Not novel: generative/flow predictors inside JEPAs (JEDI, Flow-JEPA, EpicWorldModel incl. a one-step mean-flow variant, Qantara); shortcut forcing itself (Dreamer 4); perturbed-initial-condition ensembles (weather forecasting; JEPA prior art unchecked). "We used a shortcut-forcing predictor" is not a contribution alone. Candidates:
1. Controlled, compute-matched predictor-class comparison inside a jointly trained JEPA, scored against exact simulator state, with a constant-noise control and a FLOP-matched ensemble. Open slot; frozen version done, joint version not. Main planned contribution, positive or negative.
2. Measurement setup (fair energy score, floor-corrected readouts, simulator-referenced perturbation divergence; the constant-noise control lesson).
3. Whether a JEPA predictor's spread tracks the world's physical sensitivity (0.51 for PP, 0.33-0.40 trained; one set; descriptive).
4. PP: free uncertainty from noising the context (replicated once; idea formed after seeing the first test set; noise scale 37% of latent rms; mean forecast worse than the official model's; novelty limited unless prior-art search says otherwise).
5. A shortcut-forcing method claim only if SF-joint wins at matched compute; otherwise the paper is a controlled negative result plus 2-4.

## 5. Experiments we want run (in this order; nothing before its gate)
Questions for you first: GPU count and VRAM, hours you can give, and whether you can use the Lance mirror `hf://datasets/fracapuano/lewm-pusht` or only the official `quentinll/lewm-pusht` h5 (13.1 GB compressed).
- **Step 0 (cheap, mandatory):** check that episode ids in the Lance mirror and in the official h5 are the same episodes (nobody has verified). Test episodes (400 + 400 listed in the manifests) and a 32-episode gate slice must be excluded from training.
- **Step 1 (us, laptop, hours):** diagnose the frozen shortcut recipe on validation data only; may change the SF recipe below.
- **Step 2 (you): short pilots** of D-joint and SF-joint (1-2 epochs or a subset), with stop rules: one-step teacher-forced latent MSE of SF within 10% of D; spread/error ratio within [0.3, 3] at step 1 and 15; median 1-NN distance of sampled latents to real latents <= 1.5x real-to-real; SIGReg/latent rank show no collapse.
- **Step 3 (you): full runs** only after steps 1-2 pass: D-joint and SF-joint trained by IDENTICAL code, data, epochs, optimiser, exclusions (retrain the deterministic baseline; the official checkpoint is a reference row only). E4-joint = four predictor heads on D-joint's frozen latents (cheap; four full joint models would cost 4x D-joint). Inference-only on D-joint: constant-noise control and PP. Flow-joint optional.
- **SF-joint design (starting hypothesis, frozen after Step 2):** same encoder/projector/action encoder, SIGReg 0.09, optimiser as D-joint; predictor = D-joint transformer plus (tau, d) embeddings; Dreamer-4 shortcut forcing (x-prediction, d ~ 1/U{1..K_max}, ramp weight, two-half-step bootstrap with stop-grad on the bootstrap velocity; inference K=1 and K=4). Encoder gradients through the clean x-prediction term exactly as through LeWM's MSE; noised inputs and bootstrap targets built from detached clean latents; encoder LR = predictor LR (JEDI's 0.3x only as a pre-registered ablation). Reference code in the repo: src/sf_train.py, src/shortcut_gate1.py.
- **Step 4 (scoring, per model):** re-encode the test episodes with that model's encoder, train its own readout (pool train-half-1 + validation episodes), require readout floor <= 4 px at 5/10/15 steps, then score with src/r4_score.py. Primary: energy score of decoded block xy at 15 steps, SF-joint (K=1, M=4) vs E4-joint (M=4), plus both vs the constant-noise control; effect sizes with 95% CIs; report every failed gate. The simulator reference divergence D is state-based and reusable (test2 only).
- **Shared GPUs:** checkpoint (weights, optimiser, RNG, step) every ~2k updates and resume cleanly; log GPU model, VRAM, batch, s/step; use gradient accumulation to reach the recipe batch (LeWM default 128; SIGReg and BatchNorm depend on batch size, so state the deviation).
- Time reference: on an 8 GB RTX 3060 Ti, batch 64 runs 0.27 s/step (~235 samples/s); the 100-epoch LeWM recipe would take about 9-18 days there (estimate; window count unverified), so use your lab GPUs or a reduced recipe.

## 6. Prompt for your Claude (paste as the first message)
"You are taking over an experiment on a jointly trained JEPA world model (LeWM on PushT): deterministic predictor (D-joint) versus a Dreamer-4-style shortcut-forcing diffusion predictor (SF-joint). Read in order: docs/PLAIN_ENGLISH_EXPLAINER.md, docs/DECISION_LOG.md, docs/16_prereg_attribution_study.md, docs/18_handover_arsh.md (the experiment plan, steps 0-4 and the traps), docs/05_report.md. Rules: pre-register before running and never change criteria of a run in progress; no tuning on the test sets (use validation data); retrain the deterministic baseline with the same code (the official checkpoint is only a reference); do step 0 (episode-id mapping) and the pilots with their stop rules before any long run; report failures and null results faithfully; separate model error, measurement error, training insufficiency and unsuitable environment; kill processes by PID, never pkill -f from a tool shell; one job per GPU; checkpoint and resume because lab GPUs are shared; commits must not contain Co-Authored-By lines, session links or Claude emails, and history stays untouched; push logs every ~10k updates and results to the branch `arsh-results` (summaries DONE_<job>.md, per-anchor npz files, checkpoints under 95 MB with git add -f); record results in docs/05_report.md and decisions in docs/DECISION_LOG.md. First action: report the GPU model and VRAM available and run step 0. Do not start a long run until the pilot gates pass and the coordinator has seen the numbers. Email a short update after each step."

## 7. Glossary (one line each)
Latent: compact vector summarising an image. Encoder: image to latent. Frozen encoder: weights fixed; joint/end-to-end: trained together with the predictor. JEPA: predicts in latent space. SIGReg: regulariser preventing latent collapse (LeWM). Diffusion/flow predictor: samples the next latent from noise in a few steps; shortcut forcing lets it use very few steps. Energy score: score for a sample-based forecast rewarding accuracy and honest spread (lower better). Readout/floor: translator from latent to block position and its irreducible error. E4: 4-member ensemble. PP: noised-context runs of one model. Gate: pass/fail competence check. Pre-registration: rules written before running.
