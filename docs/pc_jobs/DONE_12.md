# DONE_12: JOB_12 (two mechanism pilots), finished, no errors, no setting changed
Commands exactly as specified: `job12.py smoke` (exit 0, A_smoke.json and B_smoke.json written; smoke numbers not interpreted), `job12.py A`, `job12.py B`, JOB_7/JOB_10 venv, GPU. Part B ran concurrently with JOB_13 (CPU only). Files: results/pc/job12/{A.json, B.json, A.log, B.log, smoke.log, run.sh, *_smoke.json, timing .txt}.
Wall time: Part A 3.8 min; Part B 112.3 min (under the 4 h cap). Peak GPU memory was NOT recorded (the scripts do not log it and I did not sample nvidia-smi during the runs; at idle after the jobs the card shows 1.4 GB used). Tell me if you want it re-measured.

## Verdict blocks (verbatim from the JSON)
Part A:
```json
{"A1_shaped_step_noise_beats_isotropic": false, "A2_step_noise_adds_to_SVUT": false}
```
Part B:
```json
{"B1_TT_beats_P1_by_5pct": false, "B2_TT_beats_RO": false}
```

## Supporting numbers copied from the JSON (no interpretation)
Part A (test4, h=15; 'improvement' = fractional change as emitted, positive = first arm better; 95% episode-bootstrap CI):
| contrast | improvement | ci95 |
|---|---|---|
| STEP_SV vs STEP_ISO | -0.0038 | [-0.0463, 0.0340] |
| COMBO vs SVUT | -0.0603 | [-0.0858, -0.0377] |
| STEP_SV vs SVUT | -0.3132 | [-0.3697, -0.2645] |
| SVUT vs STEP_ISO | +0.2356 | [0.2037, 0.2694] |
Selected magnitudes (fit on pool half-0): SVUT 0.5, STEP_ISO 0.2, STEP_SV 0.25, COMBO_step 0.1. Official model h=15 mean error on test4 for reference: 20.04 px (h5 8.20, h10 14.64).
Part B (deterministic block error at h=15 on test4, seed-averaged; 3000 updates, batch 64, seeds 0,1):
| arm | seed 0 h15 (px) | seed 1 h15 (px) | wall seconds (s0 / s1) | lambda (s0 / s1) |
|---|---|---|---|---|
| official | 20.04 | 20.04 | - | - |
| P1 | 19.95 | 20.03 | 78 / 76 | - |
| RO | 17.98 | 18.25 | 1181 / 1248 | 0.066 / 0.070 |
| TT | 19.60 | 19.75 | 2013 / 2037 | 0.189 / 0.164 |
Contrasts (improvement as emitted, positive = first arm better; 95% CI): TT vs P1 +0.0161 [-0.0647, 0.0935]; TT vs RO -0.0860 [-0.1464, -0.0391]; RO vs P1 +0.0940 [0.0092, 0.1691]. Unequal compute (TT about 26x and RO about 16x P1's wall time) is reported, not corrected, as specified.
