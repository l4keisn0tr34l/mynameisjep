# Preliminary results, seed 0, 3000 steps (MEASURED, single seed, NO conclusions)
Position RMS error via an MLP probe (fit on real-frame latents); mean-predictor baseline = 0.257.
```
A_det_cn         real=0.146 tf=0.174 free1=0.101 8=0.278 16=0.283 32=0.280 (mean-baseline 0.257) rank32=15.0/15.7 std32=0.75/1.04
A_det            real=0.109 tf=0.120 free1=0.045 8=0.230 16=0.299 32=0.321 (mean-baseline 0.257) rank32=13.3/15.9 std32=0.69/1.13
A_det_sw         real=0.212 tf=0.220 free1=0.147 8=0.251 16=0.285 32=0.336 (mean-baseline 0.257) rank32=14.8/15.9 std32=0.99/1.16
B_diff_plain     real=0.116 tf=0.128 free1=0.062 8=0.228 16=0.290 32=0.293 (mean-baseline 0.257) rank32=14.4/15.9 std32=0.69/1.07
B_diff_sw        real=0.159 tf=0.198 free1=0.098 8=0.253 16=0.315 32=0.345 (mean-baseline 0.257) rank32=14.0/15.8 std32=1.06/1.09
C_diff_cn        real=0.155 tf=0.173 free1=0.090 8=0.292 16=0.352 32=0.348 (mean-baseline 0.257) rank32=13.9/15.8 std32=1.27/1.19
C_short_cn       real=0.164 tf=0.185 free1=0.095 8=0.285 16=0.348 32=0.393 (mean-baseline 0.257) rank32=10.8/15.8 std32=1.35/1.17
C_short_plain    real=0.147 tf=0.165 free1=0.078 8=0.283 16=0.350 32=0.409 (mean-baseline 0.257) rank32=9.6/15.9 std32=0.86/1.17
```
Reading (honest): the testbed is under-powered. Probe error on REAL latents is already 0.11-0.21 (floor), and every model's free-run
error reaches the mean-predictor level (~0.26) by horizon 8. So differences among baselines here are not interpretable yet: single seed,
no CIs, undertrained encoder/probe. Notably "free1" < "probe_real" for some runs, i.e. predicted latents can be *easier to probe* than
real ones -> the probe is itself a confound. Next: stronger training/probe, multi-seed, then re-compare.
No effect of DreamerV4-style tricks was demonstrated; in this run shortcut/ctx-noise variants were worse at h=32, which may well be artifact.

## SUPERSEDED (testbed bug found)
Seed-0 numbers above came from a flawed testbed: training and probe data covered only the first 2-4 steps of each trajectory
(balls never reached walls), so long rollouts were out-of-distribution. Fixed to random windows from 40-step trajectories
(probe floor 0.046 vs 0.11-0.21 before). Old outputs kept in results_v0_flawed/ for audit only. Re-running 3 seeds.
