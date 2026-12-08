# DONE_8: JOB_8 (toy Gate-1 replication + JOB_7 decomposition), PC worker report
Artifacts: results/pc/job8/ (runA.sh, stepB.py, gate1_*.json/.err, time_*.txt, stepA_table.md, stepB_D_*.npz, stepB_summary.json, logs). No settings changed; src/shortcut_gate1.py not edited. Venv: ~/ext_repos/job7/venv (torch+numpy), OMP/MKL threads 1, CPU only.
Step 0: JOB_7 npz force-added and pushed (commit 0401f2b).

## Step A: Gate 1 replication (ratios are model/true; pass flag as emitted by the script)
Commands exactly as in JOB_8: shortcut seeds 2,3,4 (--steps 100000 --mode shortcut --pboot 0.25), flow seeds 1-4 (--steps 20000 --mode flow). Wall time: shortcut about 1300-1315 s each (3 in parallel; about 22 min), flow about 222 s each (4 in parallel).
| run | K4 speed | K4 turn | K4 spread | K1 speed | K1 turn | K1 spread | GATE1_K4_pass |
|---|---|---|---|---|---|---|---|
| shortcut_seed2 | 0.976 | 0.714 | 0.626 | 0.975 | 0.571 | 0.621 | True |
| shortcut_seed3 | 0.983 | 0.877 | 0.701 | 0.980 | 0.665 | 0.663 | True |
| shortcut_seed4 | 0.974 | 0.738 | 0.648 | 0.973 | 0.591 | 0.629 | True |

| flow run | K4 speed | K4 turn | K4 spread | K64 speed | K64 turn | K64 spread | GATE1_K4_pass |
|---|---|---|---|---|---|---|---|
| flow_seed1 | 0.913 | 0.015 | 0.358 | 0.970 | 3.319 | 1.244 | False |
| flow_seed2 | 0.907 | 0.009 | 0.343 | 0.958 | 3.255 | 1.220 | False |
| flow_seed3 | 0.907 | 0.014 | 0.348 | 0.963 | 3.246 | 1.230 | False |
| flow_seed4 | 0.911 | 0.006 | 0.328 | 0.959 | 3.193 | 1.211 | False |

Reading (descriptive): all three shortcut seeds report GATE1_K4_pass = True; all four flow seeds report False (flow K4 turn ratio 0.006-0.015 and spread ratio 0.33-0.36, i.e. collapsed at K=4; at K64 turn ratio 3.2-3.3 and spread 1.21-1.24, i.e. over-dispersed). Shortcut K4 turn ratios are 0.71-0.88 and spread 0.63-0.70 (below 1, so not a perfect match; I report the flag, not my own criterion). Directional agreement across all 7 runs with a pass/fail pattern; I did not compare to your laptop numbers.

## Step B: JOB_7 decomposition (descriptive; sigma 2.5 px / 0.04 rad on ONE component, same 8 draws and seeds, same reference replay; mean D over anchors, px)
| noise on | subset | h=5 | h=10 | h=15 |
|---|---|---|---|---|
| block xy | all | 3.90 | 4.89 | 4.94 |
| block xy | early-contact | 4.04 | 5.16 | 5.12 |
| agent xy | all | 3.48 | 5.11 | 5.89 |
| agent xy | early-contact | 4.30 | 6.04 | 6.74 |
| block angle | all | 2.74 | 4.01 | 4.61 |
| block angle | early-contact | 3.14 | 4.12 | 4.96 |
| (JOB_7 all three) | all | 7.01 | 9.94 | 11.38 |
| (JOB_7 all three) | early-contact | 7.92 | 10.49 | 12.17 |
Sum of the three single-component values at h=15 (all): 15.44 vs 11.38 joint, so the effects are sub-additive. Agent xy grows most from h=5 to h=15 (x1.7 on all anchors) while block-xy noise saturates by h=10. Per-anchor D saved (stepB_D_*.npz, 256 x 8 x 3). Draw order matches job7.py (agent xy, block xy, angle drawn in the same order from the same generator), so unperturbed components are identical across the joint and single runs. No verdict.

## Time, errors
About 30 min total (Step B 2 min while Step A ran). No tracebacks; .err files contain only warnings if any.
