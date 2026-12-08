# Working schedule (set 2026-12-09 at the user's direction): internal deadline = 14 days (2026-12-23); the real deadline (~1 month) is buffer, not the plan.
Rule: every day ends with a committed result or a recorded reason there is none. Day-level gates below are hard; a missed gate triggers a scope cut, not a slip.
| Day | Date | Deliverable | Gate / decision |
|---|---|---|---|
| 0-1 | 12-09/10 | FM done (laptop) -> E4 x4 + HG -> gate-21 dry run -> freeze docs/16 -> SF lands (PC) -> score test2: main table with CIs; Q1b (O vs replay error); Q3 needs JOB_11 step 2; transfer check (flow-K4 vs SF under-dispersion on real latents) | Freeze happens BEFORE test2 scoring |
| 2 | 12-11 | Decision A (advisor + user): Q3/transfer outcome -> pick ONE of: (a) method arm (self-supervised sensitivity calibration), (b) regime 2 (jointly trained encoder), (c) both if compute allows | Method arm gets its own prereg + gate before training |
| 3-7 | 12-12..16 | Execute (a) and/or (b); PC for training, laptop for scoring; second and third seeds for the headline arms (FM, SF, E4) so the main table has seed variance | Seeds are not optional for the headline contrast |
| 8-9 | 12-17/18 | Robustness + ablations that a reviewer will ask for (K, M, noise scale sigma x0.5/1/2 for reference, clean vs perturbed context), plus whichever extra testbed is cheap | Stop adding experiments at end of day 9 |
| 10-12 | 12-19..21 | Figures, tables, full draft (intro, related work from docs/13, method/experiments, honest limits); advisor review of claims vs evidence | Every claim traced to a result file |
| 13-14 | 12-22/23 | Internal review (Arsh), fixes, final numbers frozen, reproducibility notes | Draft ready to send |
## Compute plan
Laptop (4 GB): FM, E4, HG, all scoring. PC (8 GB): SF (JOB_10), reference ensemble (JOB_11b), later regime-2/method-arm training. If regime 2 is chosen it needs: LeWM training data (13.1 GB compressed download, decompressed size unknown, plan up to ~50 GB; PC has 926 GB free) and a measured time/epoch (JOB_9 stopped before measuring); a rented GPU is only to be requested if the measured time/epoch makes the paper recipe (100 epochs) exceed ~3 days on the 3060 Ti.
## Scope guard
No new threads. The study in docs/16 is the paper's spine; (a)/(b) are the only extensions, chosen at Decision A.
