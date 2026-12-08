# Decision log: every decision, choice and approach in one file
Maintained by Claude (updated at each decision; newest state first, history below). Detailed numbers live in `docs/05_report.md`; preregistrations in docs/06, 11, 14, 16; this file is the index of WHY we did what we did. Dates are 2026-12-xx. Evidence tags: [measured] = our result; [read] = primary source read; [snippet] = search snippet only; [advisor] = advisor's input, scrutinised.

## 0. Current state (2026-12-09)
- **Research question (unchanged since the start):** what limits long-horizon predictive consistency in latent diffusion / JEPA world models, and can a new learning/inference method improve it at comparable compute?
- **Direction now (from the user's senior Arsh):** a generative (diffusion / shortcut-forcing) predictor inside a JEPA world model instead of a deterministic one. Prior-art verdict: PARTLY DONE (JEDI, Flow-JEPA, EpicWorldModel, Qantara already combine generative predictors with joint-embedding encoders); open slot = controlled, compute-matched comparison scored against EXACT simulator state. See docs/13.
- **The study (docs/16, freeze candidate):** frozen official LeWM encoder; PushT; 400-episode fresh held-out set (3139 anchors); arms O (official), E4 (4-member deterministic ensemble), HG (heteroscedastic Gaussian), FM (flow), SF (shortcut forcing); primary = energy score of decoded block xy at h=15, SF(K=1,M=4) vs E4 at equal FLOPs and samples; Q1 irreducible fraction, Q1b error vs world chaos, Q3 spread vs simulator sensitivity; conditional method arm (self-supervised sensitivity calibration) only if Q3 shows a gap.
- **Running:** laptop: FM head (matched recipe) ~46k/100k updates. PC: JOB_10 shortcut head ~26k/100k updates (val one-sample MSE K=1 0.096, K=4 0.048); JOB_11 step 2 (reference ensemble, descriptive) requested.
- **Pending decision (user):** storage for the jointly-trained-encoder regime. The PC's real free space is ~45 GB on C: (the 926 GB figure was the WSL virtual-disk ceiling, DONE_9 correction). The LeWM training data is 13.1 GB compressed (decompressed size unknown, planned up to ~50 GB) -> would NOT fit without freeing space. I will tell the user the moment it is needed: only if (1) the main table + Decision A picks the jointly-trained regime AND (2) a synthetic-batch timing test shows the 100-epoch recipe is feasible.
- **Shut-down plan REVISED (user, 12-09): PC does not shut down until the coordinator has verified every deliverable and commits docs/pc_jobs/SHUTDOWN_OK; then PC powers off; then the coordinator finishes and stops. Earlier version of this plan (below) is superseded.**
- **Coordinator stop rule (user, 12-09):** I stop only after everything is logged: results written to docs/05 and the decision log, next-step plan written to docs/HANDOFF.md and MORNING_REPORT.md, all committed and pushed. A stop is never a reason to skip write-up; if work remains that the paper needs, I plan it and record it instead of cutting it.
- **Shut-down plan (original):** user will free PC storage only when told (not yet needed). When the current queue finishes (laptop: FM -> E4/HG -> dry run -> scoring as far as the PC's files allow; PC: JOB_10, JOB_11 step 2, JOB_9b) both machines stop: PC pushes everything, writes ALL_DONE_PC.md and powers off; I commit/push, write a morning note and stop. No new jobs after that without the user.
- **Schedule:** internal 14-day pacing (to 12-23), flexible, never a reason to cut needed development (docs/17).

## 1. Standing rules and constraints (from the user / CLAUDE.md)
Pre-register before running; never change criteria of runs in progress; inference-only before training; separate failure axes (model vs measuring tool vs training vs unsuitable environment); no manufactured novelty; preserve negatives; one GPU job at a time on the laptop (RTX 3050 4 GB, hard-reset under heavy GPU+CPU load); never `pkill -f` from the tool shell (kills it, exit 144); no Co-Authored-By/session link in commits; do not impose hardware limits on the science, state requirements and let the user decide; user's overnight rule: purposeful work only, no endless purposeless runs; Codex became unavailable 12-08 (do everything with Claude, advisor, fetch agent); PC (3060 Ti 8 GB, Windows+WSL2) coordinates via git (`pc-results` branch), rules in docs/pc_jobs/PLAN_UPDATE.md.

## 2. Chronological decisions
### Phase A: toy worlds and first hypotheses (docs/00-07; before 12-08)
| Decision | Why / evidence | Outcome |
|---|---|---|
| Build a toy world with exact state (bouncing balls) and baselines A deterministic JEPA predictor, B JEDI-style EDM denoiser with random context switching, C Dreamer-4-style shortcut forcing + context noise (docs/00) | need exact-state measurement; try the idea of this very direction early | on the DETERMINISTIC toy no benefit from diffusion/shortcut/switching/context noise (docs/05 items 2, 6) |
| Propose Temporal Shortcut Forcing (TSF) (docs/03) | physical-time analogue of shortcut bootstrap | 3-seed mean 0.435+-0.277: NOT SUPPORTED; Codex review: novelty not established (overlaps Semigroup-JEPA, Deep-OSG, etc.) |
| Move to a STOCHASTIC toy (random direction kicks) with gated plan (docs/06) because deterministic data gives diffusion no job | mean-seeking MSE predictor contracts motion | [measured] K=3 diffusion loses 33-42% of true speed; K=64 less; JEDI switching cuts it but is worse on learned latents; drift persists 2.5-3.6x on 4/4 seeds with JEDI-faithful training; energy-score fine-tune (frozen encoder) failed |
| Stop relying on toys alone | toy findings did not transfer to learned latents (docs/07) | motivated moving to LeWM PushT |
### Phase B: frozen LeWM PushT and benchmark attempts (12-07/08)
| Decision | Why | Outcome |
|---|---|---|
| Use official LeWM PushT checkpoint (18M params) with heads on frozen latents; readout (probe) floor through the same pipeline | a readout must be validated like a thermometer | block (contact) error dominates excess over floor [measured] |
| Candidate A (inverse-dynamics residual as rollout check) | label-free monitor idea | dead for block error: IDM blind to block (Brief 38; I first over-claimed, advisor corrected) |
| R1 velocity sufficiency | is velocity missing from the 3-frame latent context? | ambiguous; not linked to error growth; 95% of block excess in early-contact anchors |
| Clean-Forcing-style propagation correction | published idea mapped to LeWM | weak, underpowered null (not "tested null") |
| R2 oracle-label 15-step BPTT as correctability bound | discriminating experiment | registered verdict inconclusive; then DETERMINED UNINFORMATIVE: detr15 failed to beat the K=5 head on its own latent objective (under-trained). Advisor's slicing-bug guess was checked and was wrong. My first interpretation withdrawn |
| Atari/DIAMOND route (JOB_4b etc.) and MMBench2 (JOB_6, 6b, 6c) as diffusion testbeds | want a pixel diffusion testbed with exact state | Atari inconclusive (tracker unreliable). Cup-catch: readout fixed by refitting on round-tripped frames; competent; drift gate G=1.63 [0.97, 2.94] not met; above-floor error plateaus after h~32; model/shuffled ~0.5 at h=256 = consistent, no long-horizon problem; reacher readout failed |
| Subspace diagnostic (probe-Jacobian-projected error) | advisor-suggested mechanism lead | tracks decoded error much better than total latent error (partial .64-.77; holds with an independent MLP probe and within contact/static strata) but is partly tautological and does not rank predictors at head level |
| R3 intervention test of the subspace lead (arms a/b/c from the OFFICIAL predictor; arm b target amended pre-run) | correlation is not a cure | no benefit (b -3% [-48%, +9%]; c worse; agent error worse): lead dead as a method premise; also K=5 fine-tuning from official = no gain |
| Baseline qualifier added to docs/09 | the from-scratch heads were weaker than official | earlier nulls on frozen-latent heads are on mixed baselines |
### Phase C: simulator and strategy reset (12-08 evening)
| Decision | Why | Outcome |
|---|---|---|
| Ask the user to approve a PushT simulator install (stable-worldmodel + pymunk) on the PC (JOB_7) | needed for the "is contact error irreducible?" question | approved; installed (+7.2 GB) |
| JOB_7 pre-registered replay gate then floor-sized perturbation divergence vs frozen official excess | settle Q: model error or amplified state uncertainty | replay 1.10 px (256 anchors); 2.5 px noise grows ~4.5x to 11.4 px at h=15; rho 0.55 [0.24, 1.62] = intermediate; anchor-level Spearman(D, E) only 0.10 |
| Strategy critique (user: "endless runs with no results"; advisor agreed) | effort was mis-weighted: instruments and deterministic fixes on frozen latents | recorded in docs/15; rule: an experiment runs only if it fills a cell of the paper table; kill criterion fixed |
### Phase D: Arsh's direction and the paper plan (12-08 night to 12-09)
| Decision | Why | Outcome |
|---|---|---|
| Treat "generative predictor in jointly trained JEPA" as the direction, not as an override of earlier work (user clarified) | the prompt text was Claude-generated; user wanted the 5 questions answered and to know whether we had considered it | prior-art check (docs/13): PARTLY DONE; we had already tested baselines B/C in 2 settings (toy) and a flow head on frozen LeWM (no mean gain, 10-15x under-dispersed) |
| Faithful Dreamer-4 shortcut-forcing arm, read from the primary text; correct my own mistake (first implementation trained at K_max=4, unfaithful) | strawman risk; per-frame levels, d/2 bootstrap, ramp, x-pred | Gate 1 (one-step competence on the stochastic toy) passes on 5/5 seeds at K=4 with a 25%-bootstrap-row mix (deviation from Dreamer Eq. 4 disclosed after the uniform-d setting failed); plain flow fails 4/4 (replicated on PC, JOB_8) |
| Frozen-encoder regime as primary; jointly-trained encoder (regime 2) deferred | cheap, no encoder confound; regime 2 needs training from scratch | pending the storage/timing decision above |
| Advisor critique of the plan -> docs/16 amendments | rows already published (Epic, Flow-JEPA) so the contribution is the exact-state, simulator-referenced, compute-matched scoring; E4 and FM must not be strawmen; matched compute (SF K=1,M=4 vs E4); symmetric non-degeneracy gate; no tuning on test2; fair energy-score estimator; dry-run before thresholds | applied; FM retrained with SF's recipe (old flow head was from scratch and under-dispersed) |
| Fresh held-out set test2 (400 episodes, 3139 anchors) | 32 episodes gave CIs of +-40% to +-250% and "inconclusive" verdicts | encoded; excludes gate-21 slice and the whole pool |
| Matched FM and SF trainers from official weights, new pathways zero-initialised | step 0 must equal the official predictor | verified: max difference 3e-6 |
| Drop planning success as a column | saturated (~96%) for LeWM and Flow-JEPA | not used |
| JOB_11 replay gate on test2 FAILED (mean 3.41 px > 2.5; p90 5.08 ok) | top 5% anchors = 56% of error; static-block anchors = 78%: contact-onset chaos, not missing velocity | recorded as FAILED, criterion NOT moved; reference ensemble (Step 2) run anyway, labelled descriptive; D is measured against the unperturbed replay so replay error cancels |
| Add Q1b, Q3, conditional method arm, reporting rule (effect sizes with CIs are the headline) | ambition without more run threads; user asked for something concrete and not "modest" | preregistered before any test2 model scoring |
| 14-day internal pacing, flexible | user: deadlines are pressure, not caps | docs/17 |

### Phase E: main-study result and the first method arm (12-09)
| Decision | Why | Outcome |
|---|---|---|
| Add O+sigma control, loader check, threshold reset, freeze docs/16 (tag prereg16-frozen) | advisor: energy score rewards any spread; E4/HG beating O could be mechanical | OS reproduces the dry-run advantage of E4 on gate-21 (small N), but on test2 E4 beats OS by 18% (27%/19% with other seeds; 17% even vs oracle-sigma OS) |
| Score all arms on test2 as frozen; do NOT rescue SF | SF gates failed (1-NN, TF MSE; K=4 spread); SF1 vs E4 -28% | kill criterion fires: paper = attribution + predictor-class result; recipe-vs-class caveat disclosed |
| Q1/Q1b/Q3 descriptive (replay gate failed) | honest labelling | rho depends on assumed noise (0.61/1.18/2.29 at x0.5/1/2); Q1b Spearman 0.28; Q3 spread-vs-D 0.33-0.40 for trained arms |
| Method arm PP: perturbed-context ensemble of the official model (inference-only), registered before running; grid extended once after a boundary optimum (disclosed) | E4's gain = state-dependent spread; the model's own sensitivity could supply it for free | test2: beats OS by 14% [10, 18], vs E4 -4% [-6, +13] (indistinguishable), spread tracks simulator D best (0.51); replication on test3 in progress |
| Advisor: no SF-v2 rescue; regime 2 reframed as a reviewer-critical robustness test | frozen deterministic encoder handicaps generative heads is the obvious objection | pending Decision A; storage ask goes first in the morning report |

## 3. Plan going forward (in order)
1. FM finishes (laptop) -> train E4 (4 members) + HG -> gate-21 dry run (check E4 spread; resolve CI width; set thresholds) -> freeze docs/16.
2. SF lands from PC -> score test2: main table with CIs, Q1b, transfer check (does plain flow K=4 under-disperse on real latents as on the toy?), Q3 when JOB_11 step 2 lands.
3. Decision A (with the advisor and the user): conditional method arm and/or regime 2 (jointly-trained encoder; needs storage + timing test).
4. Seeds for the headline arms; ablations; writing in parallel; advisor review of claims vs evidence.

## 4. Corrections to my own earlier claims (so the trail is honest)
Brief-38 IDM result over-interpreted -> corrected; "tested null" for Clean Forcing -> "weak underpowered null"; R2 first read ("not correctable") -> uninformative; "LeWM PushT stays the testbed" after JOB_6b -> withdrawn then restated; "all nulls on one baseline" -> mixed baselines; K_max=4 in the shortcut draft -> wrong, fixed to 64; "PC has 926 GB / ~70 GB" -> real C: free ~45 GB; subspace "dissociation is the real signal" -> not supported at head level; I told the user to expect a "modest" contribution -> withdrawn as a ceiling (floor/ceiling framing).

## 5. Where things are
Reports: docs/MORNING_REPORT.md (overnight summary), docs/PLAIN_LANGUAGE_REPORT.md (layman), docs/DECISION_MEMO_2026-12-08.md, docs/05_report.md (full experiment log), docs/HANDOFF.md. Jobs: docs/pc_jobs/JOB_*.md and DONE_*.md. Code: src/ (sf_train.py, det_arms.py, r4_score.py, shortcut_gate1.py, r3_*.py, cache_test2.py ...). Memory of rules: CLAUDE.md.
