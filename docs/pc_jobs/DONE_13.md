# DONE_13: JOB_13 (shadowing decomposition), finished, no errors
Commands as specified: smoke (2 anchors, file deleted), then `job13.py P 3` for P=0,1,2 in parallel (CPU, alongside JOB_12 on the GPU), then `job13.py summary`. Wall time 71.0 min (parts 4094-4259 s each). Files: results/pc/job13/{part0,1,2.npz, summary.json, summary.log, p*.log, run.sh}. No setting changed.

## h=15 numbers (px; from summary.json; raw = error vs recorded truth; residual = mean h=15 shadow residual; med = median residual; refined = trajectory-mean residual after local refinement)
| trajectory | raw h15 | shadow residual h15 | residual median | refined traj-mean residual |
|---|---|---|---|---|
| O | 17.26 | 6.96 | 2.85 | 4.24 |
| E4_m0 | 17.90 | 6.68 | 3.00 | 4.10 |
| E4_m1 | 19.95 | 9.08 | 4.31 | 5.21 |
| SF1_s0 | 24.35 | 11.45 | 6.36 | 6.22 |
| SF1_s1 | 24.26 | 11.78 | 6.82 | 6.21 |
| FM4_s0 | 17.32 | 6.64 | 3.17 | 4.15 |
| FM4_s1 | 17.37 | 7.21 | 3.07 | 4.37 |
| PP_s0 | 23.79 | 9.06 | 4.36 | 5.81 |
| PP_s1 | 26.31 | 10.88 | 4.27 | 6.80 |
| SVUT +v1 | 38.86 | 16.76 | 7.83 | 10.03 |
| SVUT -v1 | 40.24 | 15.87 | 7.90 | 9.93 |
| TRUE_LATENT | 3.52 | 1.88 | 1.09 | 1.84 |
| TRUE_RW | 17.26 | 11.47 | 9.92 | 7.52 |
| TRUE_STATE | 0.00 | 0.43 | 0.25 | 0.38 |

## Pre-registered comparisons, stated as numbers (descriptive, no further interpretation)
- S1 (O residual < 50% of its raw h=15 error AND well below TRUE_RW's): O 6.96 / 17.26 = 40%; TRUE_RW 11.47 (66% of its raw 17.26). Both statements hold on these numbers.
- S2 (SF1, FM4 less shadowable than O, E4, SVUT at comparable raw error): SF1 residual 11.45/11.78 (raw 24.3) is higher than O 6.96 and E4 6.68/9.08, but its raw error is also larger; FM4 6.64/7.21 (raw 17.3) is about equal to O, NOT higher. So S2 holds for SF1 and not for FM4.
- S3 (SVUT and PP largely shadowable, residual comparable to O's): SVUT residual 15.9-16.8 (raw 38.9-40.2; 41-43% of raw) is about 2.3x O's 6.96; PP 9.06/10.88 (raw 23.8/26.3; 38-41% of raw) is 1.3-1.6x O's. In ratio-to-raw terms they are comparable to O (40%); in absolute residual they are not.
- Validity: TRUE_STATE residual (0.43) is far below every model row (smallest 6.64), so the job is informative on that criterion; its raw 0.00 is trivially exact because it is the recorded states and its residual is the replay floor.
Radii (sigma units) used: 0, 0.5, 1, 2, 3 (see summary.json 'traj_mean_residual_by_radius').

## Full summary.json (verbatim)
```json
{
 "n_anchors": 400,
 "radii_sigma": [
  0.0,
  0.5,
  1.0,
  2.0,
  3.0
 ],
 "per_trajectory": {
  "O": {
   "raw_err_h5_h10_h15": [
    8.53,
    13.45,
    17.26
   ],
   "shadow_residual_h5_h10_h15": [
    3.82,
    4.11,
    6.96
   ],
   "shadow_residual_h15_median": 2.8540169542077507,
   "traj_mean_residual_by_radius": [
    11.3,
    11.3,
    8.95,
    5.69,
    4.48
   ],
   "traj_mean_residual_refined": 4.239498550231767,
   "fitted_delta_radius_median": 2.8278234192499347,
   "share_h15_residual_within_floor_plus_2px": 0.4225
  },
  "E4_m0": {
   "raw_err_h5_h10_h15": [
    7.94,
    13.43,
    17.9
   ],
   "shadow_residual_h5_h10_h15": [
    3.58,
    4.11,
    6.68
   ],
   "shadow_residual_h15_median": 3.0039773497544178,
   "traj_mean_residual_by_radius": [
    11.37,
    11.37,
    8.5,
    5.66,
    4.42
   ],
   "traj_mean_residual_refined": 4.104300865145118,
   "fitted_delta_radius_median": 2.763250013838004,
   "share_h15_residual_within_floor_plus_2px": 0.41
  },
  "E4_m1": {
   "raw_err_h5_h10_h15": [
    9.06,
    14.62,
    19.95
   ],
   "shadow_residual_h5_h10_h15": [
    4.1,
    5.36,
    9.08
   ],
   "shadow_residual_h15_median": 4.307918498806711,
   "traj_mean_residual_by_radius": [
    12.14,
    12.14,
    9.75,
    7.01,
    5.52
   ],
   "traj_mean_residual_refined": 5.211588410453924,
   "fitted_delta_radius_median": 2.95288663408021,
   "share_h15_residual_within_floor_plus_2px": 0.28
  },
  "SF1_s0": {
   "raw_err_h5_h10_h15": [
    9.93,
    17.55,
    24.35
   ],
   "shadow_residual_h5_h10_h15": [
    4.86,
    6.29,
    11.45
   ],
   "shadow_residual_h15_median": 6.363534936292195,
   "traj_mean_residual_by_radius": [
    14.37,
    14.37,
    11.65,
    8.42,
    6.64
   ],
   "traj_mean_residual_refined": 6.224271363465091,
   "fitted_delta_radius_median": 2.9999999999999996,
   "share_h15_residual_within_floor_plus_2px": 0.19
  },
  "SF1_s1": {
   "raw_err_h5_h10_h15": [
    9.89,
    17.7,
    24.26
   ],
   "shadow_residual_h5_h10_h15": [
    4.66,
    6.38,
    11.78
   ],
   "shadow_residual_h15_median": 6.82416549687102,
   "traj_mean_residual_by_radius": [
    14.34,
    14.34,
    11.67,
    8.35,
    6.53
   ],
   "traj_mean_residual_refined": 6.2110440828737055,
   "fitted_delta_radius_median": 2.999799955983489,
   "share_h15_residual_within_floor_plus_2px": 0.2125
  },
  "FM4_s0": {
   "raw_err_h5_h10_h15": [
    8.43,
    13.62,
    17.32
   ],
   "shadow_residual_h5_h10_h15": [
    3.65,
    4.07,
    6.64
   ],
   "shadow_residual_h15_median": 3.1706035223686246,
   "traj_mean_residual_by_radius": [
    11.42,
    11.42,
    8.65,
    5.77,
    4.49
   ],
   "traj_mean_residual_refined": 4.149616235308889,
   "fitted_delta_radius_median": 2.822881795150021,
   "share_h15_residual_within_floor_plus_2px": 0.39
  },
  "FM4_s1": {
   "raw_err_h5_h10_h15": [
    8.64,
    13.77,
    17.37
   ],
   "shadow_residual_h5_h10_h15": [
    3.8,
    4.34,
    7.21
   ],
   "shadow_residual_h15_median": 3.0747117651266462,
   "traj_mean_residual_by_radius": [
    11.43,
    11.43,
    8.69,
    5.92,
    4.64
   ],
   "traj_mean_residual_refined": 4.3732431964515195,
   "fitted_delta_radius_median": 2.834897672179063,
   "share_h15_residual_within_floor_plus_2px": 0.4
  },
  "PP_s0": {
   "raw_err_h5_h10_h15": [
    11.23,
    19.21,
    23.79
   ],
   "shadow_residual_h5_h10_h15": [
    4.87,
    5.73,
    9.06
   ],
   "shadow_residual_h15_median": 4.362515277699734,
   "traj_mean_residual_by_radius": [
    15.91,
    15.91,
    13.09,
    8.58,
    6.22
   ],
   "traj_mean_residual_refined": 5.80925437116945,
   "fitted_delta_radius_median": 2.9995308748924465,
   "share_h15_residual_within_floor_plus_2px": 0.28
  },
  "PP_s1": {
   "raw_err_h5_h10_h15": [
    12.98,
    20.99,
    26.31
   ],
   "shadow_residual_h5_h10_h15": [
    5.82,
    7.17,
    10.88
   ],
   "shadow_residual_h15_median": 4.27355692122209,
   "traj_mean_residual_by_radius": [
    17.13,
    17.13,
    13.99,
    9.49,
    7.19
   ],
   "traj_mean_residual_refined": 6.803271112705241,
   "fitted_delta_radius_median": 2.9986376188972645,
   "share_h15_residual_within_floor_plus_2px": 0.3125
  },
  "SVUT_p1": {
   "raw_err_h5_h10_h15": [
    17.23,
    31.66,
    38.86
   ],
   "shadow_residual_h5_h10_h15": [
    7.25,
    11.85,
    16.76
   ],
   "shadow_residual_h15_median": 7.829408787992354,
   "traj_mean_residual_by_radius": [
    24.48,
    24.48,
    21.02,
    14.81,
    10.64
   ],
   "traj_mean_residual_refined": 10.031242178465343,
   "fitted_delta_radius_median": 3.0,
   "share_h15_residual_within_floor_plus_2px": 0.1825
  },
  "SVUT_m1": {
   "raw_err_h5_h10_h15": [
    17.93,
    33.01,
    40.24
   ],
   "shadow_residual_h5_h10_h15": [
    7.5,
    11.75,
    15.87
   ],
   "shadow_residual_h15_median": 7.8967672651678615,
   "traj_mean_residual_by_radius": [
    25.24,
    25.24,
    22.01,
    15.36,
    10.79
   ],
   "traj_mean_residual_refined": 9.930096641047596,
   "fitted_delta_radius_median": 3.0,
   "share_h15_residual_within_floor_plus_2px": 0.1125
  },
  "TRUE_LATENT": {
   "raw_err_h5_h10_h15": [
    3.19,
    3.42,
    3.52
   ],
   "shadow_residual_h5_h10_h15": [
    1.89,
    1.77,
    1.88
   ],
   "shadow_residual_h15_median": 1.0938576318075381,
   "traj_mean_residual_by_radius": [
    4.33,
    4.33,
    3.13,
    2.25,
    2.01
   ],
   "traj_mean_residual_refined": 1.8365130488074675,
   "fitted_delta_radius_median": 2.048048843476434,
   "share_h15_residual_within_floor_plus_2px": 0.8425
  },
  "TRUE_RW": {
   "raw_err_h5_h10_h15": [
    10.34,
    14.14,
    17.26
   ],
   "shadow_residual_h5_h10_h15": [
    6.43,
    7.84,
    11.47
   ],
   "shadow_residual_h15_median": 9.918991012466588,
   "traj_mean_residual_by_radius": [
    12.79,
    12.79,
    11.23,
    9.09,
    7.81
   ],
   "traj_mean_residual_refined": 7.523726960014314,
   "fitted_delta_radius_median": 2.9999999999999996,
   "share_h15_residual_within_floor_plus_2px": 0.0825
  },
  "TRUE_STATE": {
   "raw_err_h5_h10_h15": [
    0.0,
    0.0,
    0.0
   ],
   "shadow_residual_h5_h10_h15": [
    0.35,
    0.24,
    0.43
   ],
   "shadow_residual_h15_median": 0.2479703788622486,
   "traj_mean_residual_by_radius": [
    1.92,
    1.92,
    1.08,
    0.7,
    0.62
   ],
   "traj_mean_residual_refined": 0.38330275471365044,
   "fitted_delta_radius_median": 0.8284158601124098,
   "share_h15_residual_within_floor_plus_2px": 1.0
  }
 }
}```
