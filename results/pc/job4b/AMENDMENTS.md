# Amendment log (JOB_4b)
- 2026-12-08 ~20:55 IST: coordinator AMENDMENT 1 (docs/pc_jobs/JOB_4b_AMENDMENT_1.md) received by the PC agent after pushing BREAKOUT_STATUS.md. Prereg files unchanged. v1 Breakout files (palette, labels, tracker_validation.json, logs) are kept as is.
- Authorized: one time-boxed tracker v2 per failing game, validated on FRESH calibration games (new seed namespace, fresh output root, same prereg thresholds); descriptive pixel/feature attribution analysis (secondary, non-decision-bearing).
- Order: finish Pong (already collected under root seed 32004; Pong tuning uses games 1-16, validation games 17-32 have not been inspected), then Breakout v2 (fresh root results/pc/job4b_v2, root seed 32104, using src/diamond_probe_v2.py), then Boxing.
