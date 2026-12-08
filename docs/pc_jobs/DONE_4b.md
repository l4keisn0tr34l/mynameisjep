# DONE_4b: JOB_4b (headless pretrained DIAMOND inference), PC worker report
Sections A-E of docs/pc_jobs/JOB_4b_prereg.md were run for Breakout, Pong and Boxing; section F (RAM perturbation) was deferred as instructed. AMENDMENT 1 (docs/pc_jobs/JOB_4b_AMENDMENT_1.md, log in results/pc/job4b/AMENDMENTS.md) was applied. No prereg threshold or decision rule was changed. All times are wall clock on the RTX 3060 Ti (8 GB), member-chunk 4, Euler K=3 default sampler.

## What was run
| Game | Root / seed | Collect | Tracker | Score |
|---|---|---|---|---|
| Pong | results/pc/job4b, 32004 | 160 windows (32 cal + 128 test) | frozen on cal 1-16, validated once on 80 labels of cal 17-32: PASS first attempt | 74 min, exit 0 |
| Breakout v1 | results/pc/job4b, 32004 | collected | validation FAILED (ball recall 0.797 < 0.90); physical scores never run (see BREAKOUT_STATUS.md) | not scored |
| Breakout v2 (AMENDMENT 1) | results/pc/job4b_v2, 32104 (fresh) | 14 min | tuned on old tuning games 1-16 only; validated once on 80 fresh blind labels: PASS (ball n=72 P .986 R .972 med .32 px p90 .71; paddle P=R=1) | 73 min (summary re-aggregated after one crash, see errors) |
| Boxing | results/pc/job4b, 32004 | 18 min | frozen on cal 1-16, validated once on 80 labels of cal 17-32: PASS first attempt (both fighters P=R=1.0, median 0.47 px, p90 1.2 px) | 73 min, exit 0 |
| Descriptive (pixel MSE, DIAMOND-encoder feature) section D | all three, same roots/seeds | | no tracker | Pong ~32 min, Boxing ~29 min, Breakout ~29 min (src/diamond_descriptive.py) |
Hand labels are my visual estimates (+-1 px, looser for Boxing arm-extended poses), committed before the tracker ever saw them. Boxing position = centroid of the whole sprite incl. extended arm (the tracker computes the same quantity, so label/tracker definitions are shared).

## Registered decision (src/diamond_probe_v2.py --stage decision on results/pc/decision_combined)
**inconclusive**: 4 of 9 game x arm cells assessed (Pong and Breakout v2 newest/full), none with excess lower CI > 0.10, so no "fixable defect"; "no fixable defect" needs all nine assessed. Boxing: competent = False (object-level skill vs persistence at h=16 is 1.107, CI 0.915-1.337; pixel skill passes), so its attribution is not assessed. replace arm unassessed in all three games (reference-stability gate: sampler-reference distances are 0 / below the 0.1 floor on true contexts).

## Results table (registered physical loss; no interpretation beyond the decision rules)
| Game | competent | newest: recovery / null / excess [sim. CI] | full: recovery / null / excess [sim. CI] | replace | spread G2 h=1 / h=8 | left-right (+/-, p, positive_test) |
|---|---|---|---|---|---|---|
| Pong | True | -0.699 / 0.218 / -0.917 [-3.253, 0.064] | 0.472 / 0.218 / 0.254 [-0.776, 0.946] | not assessed | unresolved / unresolved | 4/6, 0.75, False |
| Breakout v2 | True | -0.046 / 0.532 / -0.579 [-1.643, 0.191] | 0.432 / 0.532 / -0.100 [-0.977, 0.635] | not assessed | unresolved / unresolved | 7/5, 0.77, False |
| Boxing | False | (computed, not assessed) 0.196 / 0.577 / -0.381 [-0.699, -0.090] | (not assessed) 0.494 / 0.577 / -0.083 [-0.320, 0.144] | not assessed | small rel. to error / detectable, covaries | 52/76, 0.042, False |

## DESCRIPTIVE (AMENDMENT 1 item 5; no decision weight; 'fixable defect' rule NOT applied)
Same arms, nulls and bootstrap/Bonferroni intervals with pixel MSE and DIAMOND-encoder feature MSE (stable-reference check uses the ratio condition only, no absolute floor). Excess = recovery - null [simultaneous CI].
| Game | metric | newest | full | replace |
|---|---|---|---|---|
| Pong | pixel | -0.660 [-0.741, -0.579] | -0.386 [-0.684, -0.131] | -0.121 [-0.130, -0.115] |
| Pong | feature | -0.268 [-0.852, 0.059] | 0.187 [-0.618, 0.691] | -0.170 [-0.647, -0.007] |
| Boxing | pixel | -0.356 [-0.472, -0.250] | -0.289 [-0.409, -0.174] | -0.070 [-0.112, -0.032] |
| Boxing | feature | -0.404 [-0.523, -0.292] | -0.318 [-0.438, -0.206] | -0.072 [-0.124, -0.024] |
| Breakout v2 | pixel | -0.585 [-1.017, -0.265] | -0.126 [-0.458, 0.092] | -0.112 [-0.140, -0.089] |
| Breakout v2 | feature | -0.327 [-0.629, -0.054] | 0.093 [-0.237, 0.364] | -0.045 [-0.085, -0.027] |
Competence (pixel skill vs persistence/shuffle at h=8,16): passes in all games for both metrics. Feature-metric "full" intervals are wide (upper limits 0.69 Pong, 0.36 Breakout), so an excess is not excluded there. Files: results/pc/descriptive/*_descriptive.json.

## Deviations
1. Amendment 1 applied as written (Breakout v2 on fresh games/seed 32104, fresh root, new labels). Breakout v1 files stay as is.
2. src/diamond_probe_v2.py (Tracker sub-rules, --root-seed) used for Breakout v2 and collect/score of Boxing; Boxing score additionally runs through src/diamond_v2_boxing.py (runtime wrapper adding a "merge" option for dithered sprites and the aggregation fix). Pong used the unmodified probe. All changes: results/pc/job4b/CHANGES.md items 1-5.
3. The decision stage reads one root; Breakout v2 lives in job4b_v2, so I built results/pc/decision_combined (copies of the three summary.json). An earlier decision.json written inside job4b (Pong only) was deleted.
4. Boxing tracker needed the merge extension; this was the single registered attempt for Boxing (passed).
5. The descriptive script's accumulation null uses Gram matrices (verified equal to the probe's, max diff 3e-16 on random data); reference-stability check uses the ratio condition only.
6. JOB_6 was not seen until asked; I was not polling main while my own jobs ran. About 2 h of GPU time were idle between Boxing collection finishing and my starting its tracker work, because a waiter used a self-matching pgrep. Neither affects results.

## Errors (verbatim where short)
- `python3 -m venv` (setup): ensurepip missing; user installed python3.12-venv.
- JOB_1 eval: state_dict key mismatch with transformers 5.26.0; pinned 4.57.6 (DONE_1.md).
- Breakout v1 tracker gate: ball recall 0.797 < 0.90, recorded not re-tuned (BREAKOUT_STATUS.md).
- Breakout v2 scoring end: `KeyError: 'branch_spread'` in average_scores (anchors with no valid branch). A first fix edit to the probe file then failed with `ValueError: Inputs differ from .../manifest.json. Use a fresh output directory.` (probe sha256 is locked); reverted and fixed at runtime via src/diamond_v2_resummarize.py. No per-anchor score changed. Logs: results/pc/job4b_v2/score_Breakout_firstrun_failed.log.
- My own scripts: `ValueError: Domain 'cup' does not exist` (JOB_6, wrong suite name); `Invalid tracker rule` from a wrong colour ramp in Boxing tuning; both fixed before any registered result.

## Caveats the coordinator should weigh (not changes to criteria)
Trackers were validated on REAL frames only, not on model-generated frames at h=16/32; precision/recall are trivially 1.0 for always-visible objects (Pong, Boxing), so only position error is informative; replace arm is unassessable in all games; the registered verdict cannot reach "no fixable defect". See results/pc/job4b/BOXING_STATUS.md, PONG_STATUS.md, BREAKOUT_STATUS.md and docs/pc_jobs/JOB_4b_INTERPRETATION_NOTE.md.

## Follow-on
JOB_6 steps A-B (CPU) passed (results/pc/job6/). Step C (GPU) starts now that DONE_4b exists.
