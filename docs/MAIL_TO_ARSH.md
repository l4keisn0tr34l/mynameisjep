# Handover and proposal: where does long-horizon uncertainty in JEPA world models come from? (PushT / LeWM; ICML 2027 target)
Updated 2026-12-10. Read together with IDEAS_FOR_ARSH.pdf (all ideas, the research-question options, risks); where they differ, IDEAS_FOR_ARSH is newer. Self-contained: you do not need repo access to read this. Part 8 is a prompt for your Claude; it assumes access to our private GitHub repo `mynameisjep` (we will share it if you want it).

## 1. Summary in five lines
1. You were right: LeWM trains its encoder jointly. Everything we measured so far used the released LeWM PushT checkpoint with the encoder **held fixed by us** (a hardware/disk compromise). So none of it yet tests your jointly trained idea.
2. On that frozen encoder, a 4-model deterministic ensemble beat flow, Gaussian-spread and shortcut-forcing heads; even constant noise beat the generative heads. The shortcut head ran once and failed its own checks, so this is weak evidence about shortcut forcing.
3. New today, on 400 fresh episodes: perturbing the model's starting state by a tiny amount **along the directions the model is most sensitive to** (computed from its own gradients) beats the trained 4-model ensemble by 14% (95% CI 6-22%), with one model and no training. Not an artefact of the evaluation readout (checked with an independent readout). Caveat found since: its individual predicted futures are the least physically realistic of all methods; it wins on where it puts its spread.
4. Following your "expand the RQ, not the method": the research question and three ways to widen it are in IDEAS_FOR_ARSH.pdf (Part 3 here is the earlier version, kept for reference).
5. We read the closest papers (Part 5). The specific combination looks open; pieces of it are not new.

## 2. Results so far (energy score of predicted block position at 15 model steps = 75 frames; pixels; lower is better; pre-registered; paired episode bootstrap)
| Method (frozen LeWM encoder, official predictor unless stated) | test2 | test3 | test4 (fresh) |
|---|---|---|---|
| Official predictor, deterministic | 18.2 | 21.3 | 20.0 |
| + constant random noise (control) | 15.4 | 18.0 | 16.9 |
| Flow head, 4 steps (trained) | 16.1 | 17.9 | - |
| Gaussian-spread head (trained) | 16.0 | - | - |
| Shortcut forcing, 1 step (trained, 1 run, failed its gates) | 17.6 | 20.1 | - |
| 4-model deterministic ensemble (trained) | 12.6 | 14.3 | 13.1 |
| Large random noise on the starting latents (PP) | 13.1 | 15.7 | 14.3 |
| **Tiny perturbations along the model's most-sensitive directions (SVUT)** | - | - | **11.2** |
Each test set is 400 episodes never used for training any head. SVUT's perturbation size and PP's were chosen only on separate training-pool episodes; test4 was encoded after SVUT was specified and its pass/fail rule written down. How SVUT works: compute how the predicted block position at step 15 changes with the 3 starting latents (a 2x576 Jacobian, by back-propagation through the 15-step rollout), take its two strongest directions, and run 4 rollouts from the start nudged +/- along each (the "sigma points" of the unscented transform). In weather forecasting this family is called singular-vector or bred-vector ensembles.
Honest limits: one environment; frozen encoder; it needs a readout of the quantity of interest (here block position, as weather needs a chosen norm); about 2x the ensemble's inference compute but zero training; the average forecast does not improve, the gain is putting spread in the right places; the simulator check that replays real episodes failed our accuracy gate on test2, so simulator-based numbers are indicative only. Possible leak (unverified): the official LeWM may have trained on windows of our test episodes (its split is random by window).

## 3. Earlier version of the research question (superseded: see IDEAS_FOR_ARSH.pdf, Parts 2-4)
**Where does long-horizon prediction uncertainty in latent (JEPA) world models come from, and what predictor, encoder training and inference does each source require?**
The organising math is standard probability: the future given what the model saw is a mixture over what the current state could be, so the spread splits exactly into (a) the world's own randomness given the exact state, plus (b) not knowing the exact state, amplified by the dynamics. Two more sources sit on top: (c) information the camera never sees, and (d) the model's own errors.
Hypotheses (each can fail):
- H1 In near-deterministic contact tasks, (b) dominates: propagating starting-state uncertainty (ensembles, SVUT) beats per-step generative predictors at equal compute. Today's results support this on frozen PushT.
- H2 When the world is genuinely random, per-step generative predictors (diffusion / shortcut forcing) win, and only if the encoder keeps the randomness visible (joint training matters).
- H3 With hidden information neither mechanism is enough; uncertainty must be carried over time.
- H4 Joint encoder training changes the balance between (a) and (b), so frozen-encoder conclusions need not transfer.
How we test it: the physics simulator lets us switch each source on and off and measure (a) and (b) exactly: re-run from the same state with fresh randomness for (a), nudge the state for (b); add random pushes for genuine randomness; hide parts of the image for (c). Then compare predictor classes, frozen vs jointly trained, at equal compute. Your shortcut-forcing predictor gets its fair test where it should win (H2).
Minimum version for ICML: PushT with the source knobs + one second environment (Cube or Two-Room; LeWM ships checkpoints), frozen and jointly trained, three predictor classes (deterministic ensemble, per-step generative incl. shortcut forcing, starting-state propagation incl. SVUT and a learned version).

## 4. Comparison with JAM (arXiv 2612.10944; checked against the PDF)
| | JAM | LeWM | Ours |
|---|---|---|---|
| Task / data | multi-view robot control with language: LIBERO 98.4%, RoboTwin 2.0 84.64% | PushT etc., planning | PushT + one more LeWM environment; JAM's set-up not replicable (code unreleased) |
| Encoder | DINOv3 ViT-S, frozen 1,000 updates then last 8 blocks adapt; frozen backbone costs 4.5 points | ViT-tiny, jointly trained | frozen (done) and jointly trained (planned, your runs) |
| Predictor | causal transformer, average latent velocity, MSE, one pass | autoregressive transformer, MSE | deterministic, ensembles, shortcut forcing, starting-state propagation |
| Regularisers | subspace VISReg + motion alignment | SIGReg | SIGReg |
| Uncertainty | none; no diffusion, no Dreamer 4 | none | the subject of the paper |
| Its stated limits | near-contact response weakly constrained; sparse off-nominal coverage; multi-step rollouts future work | | exactly what we measure |

## 5. Prior art we read (main text of each; appendices partly summarised)
- **Not all world models can doubt** (2611.34830): LeWM vs DreamerV3 on 10 environments; epistemic uncertainty only (Laplace); perturbs simulator states to test whether uncertainty REACTS; no forecast distributions, no aleatoric/hidden-information sources, no proper scores.
- **Nothing to Disagree About** (2611.38748): DINO-WM on frozen DINOv2, Push-T, probe vs simulator state; 3-model ensemble disagreement for out-of-distribution detection; no state perturbation, no generative predictors, no proper scores.
- **MDN-VJEPA** (2610.13956) and **VJEPA** (2601.14354, ICML 2026): probabilistic JEPA predictors on synthetic tasks; no source separation, no ensembles/noise baselines.
- **StocBench** (2608.22309): fluid-flow benchmark separating randomness from model error with a deterministic control; no starting-state source; no latent/JEPA models.
- **ACPC** (2608.12939): perturbs JEPA image histories as a robustness diagnostic only; no forecasts, no uncertainty.
- **Huge Ensembles / SFNO** (2408.03100, weather): bred-vector starting-state perturbations (forward runs only) plus 29 retrained models; each alone is under-dispersed, together calibrated. Closest method ancestor of SVUT.
What looks open: propagating starting-state uncertainty through a learned latent world model along its own Jacobian directions as the forecast distribution; separating starting-state, randomness and hidden-information sources with simulator ground truth for JEPA world models; mapping predictor classes to sources. Not new and to be cited: perturbing simulator states (2611.34830), Push-T with probe-vs-simulator scoring (2611.38748), singular/bred-vector ensembles (weather).

## 6. Plan to ICML 2027 (abstract 14 Jan, paper 22 Jan; please confirm). Dates hold; the content of each stage depends on the option you pick
| Dates | Us | You (lab GPUs) |
|---|---|---|
| now - 12-20 | label-free SVUT (directions in latent space); learned state-dependent starting uncertainty; SVUT + ensemble combined; simulator knobs for randomness and hidden information (PC) | step 0: check episode ids match between the Lance mirror and the official h5; short pilots of jointly trained deterministic and shortcut-forcing models |
| 12-20 - 01-02 | second environment (frozen); a short theory note (first-order propagation, calibration) | full jointly trained runs, plus versions on stochastic PushT |
| 01-02 - 01-10 | score everything once on fresh test sets; figures; draft | |
| 01-10 - 01-22 | abstract, review, submit | review |

## 7. Experiments for your GPUs (needed for every option; exact specs follow once you pick an option; details in the repo docs/18_handover_arsh.md)
- Step 0 (mandatory): verify episode ids are the same episodes in both data sources; exclude our test episodes (manifests in the repo) from training.
- Short pilots, then full runs, of D-joint (LeWM recipe, retrained with the same code, not the official checkpoint) and SF-joint (same encoder recipe; Dreamer-4 shortcut forcing: x-prediction, step size d ~ 1/U{1..K_max}, ramp weight, two-half-step bootstrap with stop-grad; encoder gradients through the clean term as in LeWM's MSE; noised inputs and bootstrap targets from detached latents; encoder LR = predictor LR). Pilot stop rules: SF one-step error within 10% of D; spread/error within [0.3, 3]; samples stay near real latents; no collapse.
- Then the same two on stochastic PushT (random pushes injected; we will provide the data generator).
- Lab GPU rules: checkpoint and resume every ~2k updates; log GPU, batch, s/step; reach batch 128 by accumulation if needed (state it).
- Reference: an 8 GB RTX 3060 Ti runs batch 64 at 0.27 s/step; LeWM's 100 epochs would be ~9-18 days there.

## 8. Prompt for your Claude (paste as the first message)
"You are joining a research project on uncertainty in jointly trained JEPA world models (LeWM on PushT). Read in order: docs/PLAIN_ENGLISH_EXPLAINER.md, docs/20_broader_research_question.md, docs/19_thesis_initial_condition_uncertainty.md, docs/18_handover_arsh.md (your experiment plan and its traps), docs/DECISION_LOG.md, docs/05_report.md. Rules: pre-register before running and never change criteria of a run in progress; no tuning on test sets (use validation data); retrain the deterministic baseline with the same code; do step 0 (episode-id mapping) and the pilots with their stop rules before any long run; report failures faithfully; separate model error, measurement error, under-training and unsuitable environment; kill processes by PID, never pkill -f from a tool shell; one job per GPU; checkpoint and resume because GPUs are shared; commits must not contain Co-Authored-By lines, session links or Claude emails and history stays untouched; push logs every ~10k updates and results to branch `arsh-results` (DONE_<job>.md summaries, per-anchor npz files, checkpoints under 95 MB with git add -f); record results in docs/05_report.md and decisions in docs/DECISION_LOG.md. First action: report the GPU model and memory available and run step 0. Do not start a long run until the pilot gates pass and the coordinator has seen the numbers. Email a short update after each step."

## 9. Questions for you
1. Which research-question option (A, B or C in IDEAS_FOR_ARSH.pdf) do you want?
2. Which GPUs and how many hours can you give, and which data source can you use?
3. Second environment: Cube (contact-rich) or Two-Room (navigation, partly hidden)?
4. Anything from your side we should cite or compare against?

## 10. Glossary
Latent: compact vector summarising an image. Encoder: image to latent; frozen = weights fixed, jointly trained = trained together with the predictor. JEPA: predicts in latent space. SIGReg: LeWM's anti-collapse regulariser. Diffusion/flow/shortcut forcing: predictors that sample the next latent from noise in a few steps. Ensemble: several separately trained copies. Energy score: score for a set of sampled forecasts, rewards accuracy and honest spread (lower better). Jacobian: how the output changes with small input changes; its strongest directions are where small errors grow fastest. Pre-registration: pass/fail rules written before running.
