# Amendment log (JOB_4b)
- 2026-12-08 ~20:55 IST: coordinator AMENDMENT 1 (docs/pc_jobs/JOB_4b_AMENDMENT_1.md) received by the PC agent after pushing BREAKOUT_STATUS.md. Prereg files unchanged. v1 Breakout files (palette, labels, tracker_validation.json, logs) are kept as is.
- Authorized: one time-boxed tracker v2 per failing game, validated on FRESH calibration games (new seed namespace, fresh output root, same prereg thresholds); descriptive pixel/feature attribution analysis (secondary, non-decision-bearing).
- Order: finish Pong (already collected under root seed 32004; Pong tuning uses games 1-16, validation games 17-32 have not been inspected), then Breakout v2 (fresh root results/pc/job4b_v2, root seed 32104, using src/diamond_probe_v2.py), then Boxing.

## Breakout v2 validation (one-shot, 2026-12-07T16:50:00+00:00)
Fresh root results/pc/job4b_v2, root seed 32104, 32 cal + 128 test games, labels = Breakout-v2-calibration-labels.json (80 blind hand labels, visual estimates +-1 px, committed before the tracker saw them; labels from a grid-overlay montage). Result (registered thresholds): ball n=72 visible, precision 0.986, recall 0.972, median 0.32 px, p90 0.71 px: PASS; paddle n=80, P=R=1.0, median 0.02, p90 0.35: PASS. Sticky-action check ran (sticky.json). Full scoring started after validation.

## Boxing tracker validation (one-shot, 2026-12-07T20:32:49+00:00)
Tuned on calibration games 1-16 only; validated once on 80 hand labels of games 17-32 (visual centroid estimates of whole sprites incl. extended arm, +-1 px, more for arm-extended poses; committed before the tracker saw them). white_player: n=80, P=R=1.0, median 0.47 px, p90 1.23 px PASS; black_player: n=80, P=R=1.0, median 0.46 px, p90 1.26 px PASS. No v2 needed for Boxing.
