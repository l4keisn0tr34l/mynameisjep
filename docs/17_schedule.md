# Working schedule (set 2026-12-09 at the user's direction): internal deadline = 14 days (2026-12-23); the real deadline (~1 month) is buffer, not the plan.
Rule (revised at the user's direction, same day): the dates are a pacing device and are flexible. They exist to keep pressure on, not to cut development: if something needed for a publishable paper is not ready, we re-plan and keep it, we do not omit it to hit a date. Every day still ends with a committed result or a recorded reason there is none; a missed gate triggers a re-plan with the advisor.
| Day | Date | Deliverable | Gate / decision |
|---|---|---|---|
| 0-1 | 12-09/10 | FM done (laptop) -> E4 x4 + HG -> gate-21 dry run -> freeze docs/16 -> SF lands (PC) -> score test2: main table with CIs; Q1b (O vs replay error); Q3 needs JOB_11 step 2; transfer check (flow-K4 vs SF under-dispersion on real latents) | Freeze happens BEFORE test2 scoring |
| 2 | 12-11 | Decision A (advisor + user): Q3/transfer outcome -> pick ONE of: (a) method arm (self-supervised sensitivity calibration), (b) regime 2 (jointly trained encoder), (c) both if compute allows | Method arm gets its own prereg + gate before training |
| 3-7 | 12-12..16 | Execute (a) and/or (b); PC for training, laptop for scoring; second and third seeds for the headline arms (FM, SF, E4) so the main table has seed variance | Seeds are not optional for the headline contrast |
| 8-9 | 12-17/18 | Robustness + ablations that a reviewer will ask for (K, M, noise scale sigma x0.5/1/2 for reference, clean vs perturbed context), plus whichever extra testbed is cheap | Aim to stop adding experiments around day 9, but extend if a reviewer-critical experiment is still missing |
| 10-12 | 12-19..21 | Figures, tables, full draft (intro, related work from docs/13, method/experiments, honest limits); advisor review of claims vs evidence | Every claim traced to a result file; writing can start earlier than planned and overlap experiments |
| 13-14 | 12-22/23 | Internal review (Arsh), fixes, final numbers frozen, reproducibility notes | Draft ready to send (flexible) |
## Compute plan
Laptop (4 GB): FM, E4, HG, all scoring. PC (8 GB): SF (JOB_10), reference ensemble (JOB_11b), later regime-2/method-arm training. If regime 2 is chosen it needs: LeWM training data (13.1 GB compressed download, decompressed size unknown, plan up to ~50 GB; PC has 926 GB free) and a measured time/epoch (JOB_9 stopped before measuring); a rented GPU is only to be requested if the measured time/epoch makes the paper recipe (100 epochs) exceed ~3 days on the 3060 Ti.
## Scope guard
No purposeless threads (the user's standing rule), but nothing the paper needs is dropped for schedule reasons. The study in docs/16 is the paper's spine; (a)/(b) are the only extensions, chosen at Decision A.

## UPDATE 2026-12-09: real target = ICML 2027 (from a Google AI overview screenshot; verify on the official ICML dates page): abstract Jan 14 2027, full paper Jan 22 2027 (AoE). ~44 days from today. The 14-day pacing above is superseded by this calendar (still flexible pacing, not a scope cut):
| Dates | Goal | Gate |
|---|---|---|
| 12-09 to 12-12 | Check 1 (small structured perturbations vs PP, docs/19) on fresh test4; prior-art reading (ACPC, SFNO bred vectors, PETS, one CRPS-ensemble paper) | If Check 1 fails: switch to the comparison-paper plan and tell the user at once |
| 12-12 to 12-20 | Source decomposition (Check 2); learned starting-uncertainty head (Check 3); Arsh: ID check + short joint pilots of D/SF | Pilot gates before any long run |
| 12-20 to 01-02 | Arsh: full joint runs; us: second environment (Cube or Two-Room, frozen pipeline); theory note (first-order propagation, calibration); seeds | Freeze all designs before scoring on a fresh test set |
| 01-02 to 01-10 | Score everything once; figures; draft | No new methods after 01-05 |
| 01-10 to 01-14 | Abstract (due 01-14); advisor/Arsh review | |
| 01-14 to 01-22 | Full paper; reproducibility notes; submit | |
