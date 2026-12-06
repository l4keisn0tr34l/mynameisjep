# Gate 8 · Random switching and short self-rollout

## Protocol

Compare the saved Gate 5 flow x-prediction checkpoints with S (random switching) and R (short self-rollout) at seeds 1, 2, and 3. Each comparator starts from the seed-matched flow initialization and uses the same 16,000 simulated 40-frame paths, displacement normalization, batch size 384, x-prediction MSE, AdamW, learning-rate schedule, and 10,000 optimizer updates as the saved baseline. Each update has one supervised next frame. The extra sampling passes for S and R increase forward-pass compute.

- **S:** Independently per batch, with probability 0.5, sample one frame from the two preceding true frames and substitute it for the latest frame of the supervised context. Use the two true frames of the supervised context on the other batches.
- **R:** On half the batches in expectation, draw a depth uniformly from 2, 3, and 4 and advance that many times from a true two-frame prefix. Use the last two generated frames as context for the loss. Use the true two-frame context on the other batches.
- Generate training contexts with the same three-step flow Euler sampler for S and R, with independent noise per generated frame and stop-gradient through all generated frames. Supervise the subsequent true position from the same path and time. In the flow's displacement coordinates, subtract the latest conditioning position from that target before normalizing. On a generated batch, keep the baseline's sampled target offset if it has enough preceding frames and resample it uniformly from eligible offsets otherwise.

Use the Gate 6/7 held-out protocol with 1,024 paths and 16 ensemble members per seed. Within each seed, the paths, starting offsets, and Gaussian arrays are shared across arms and K. Run plain flow Euler sampling with K=3 and K=64. Feed back the raw sampled positions. Measure the fraction of displacements below 0.02 at h8, h16, and h24, the h24 signed mean speed deficit relative to the realized simulator mean, and empirical coordinate CRPS at h24. The Gate 7 one-step metric is the fraction of draws below 0.02 from true starting contexts with incoming speed in [0.02, 0.05] and wall clearance above 0.05 + 10⁻⁶. Its first-step noise also starts the rollout.

Report the mean and sample standard deviation over seeds. Assess each K separately. Count a joint improvement when the seed-mean absolute h24 tail error relative to the simulator, absolute speed deficit, and CRPS are all lower than the baseline. Examine paired differences at every seed and report the earlier horizons and true-context inflow alongside the joint comparison.

## Training

Each seed completed 10,000 updates. Depth zero is teacher forcing. Jobs ran on CPU with one OpenMP and one PyTorch thread per process. The displacement scale matched the corresponding saved baseline exactly for each seed.

| Arm | Seed | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Seconds | Checkpoint in `ckpt/` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S | 1 | 5028 | 4972 | 0 | 0 | 0 | 89.5 | `gate8-s-seed1.pt` |
| S | 2 | 4973 | 5027 | 0 | 0 | 0 | 91.0 | `gate8-s-seed2.pt` |
| S | 3 | 4998 | 5002 | 0 | 0 | 0 | 89.6 | `gate8-s-seed3.pt` |
| R | 1 | 4951 | 0 | 1704 | 1646 | 1699 | 145.8 | `gate8-r-seed1.pt` |
| R | 2 | 5052 | 0 | 1642 | 1579 | 1727 | 125.2 | `gate8-r-seed2.pt` |
| R | 3 | 4978 | 0 | 1716 | 1670 | 1636 | 138.9 | `gate8-r-seed3.pt` |

A constant-endpoint check verified frame indexing and generated-context shifts at depths 0–4 and stop-gradient at the generated depths.

## Outcome

**S beat the saved flow on the joint h24 criterion at K=3. Neither comparator beat it at K=64. R missed the criterion at both K values.**

- At K=3, S lowered the h24 slow-tail fraction from 48.52% to 12.79%, the mean absolute speed deficit from 42.38% to 6.25%, and CRPS from 0.14353 to 0.14160. All three improvements held on every seed. True-context slow-bin inflow increased from 2.50% to 5.13%. R lowered the h24 tail to 11.47%, with a 49.26% mean speed overshoot and worse CRPS on all three seeds.
- At K=64, S and R lowered the h24 slow-tail fraction on every seed, to means of 3.80% and 1.08% versus 22.23% for flow. Both increased the absolute speed deficit, CRPS, and true-context slow-bin inflow on all three seeds. R seed 3 reached a mean h24 displacement of approximately 8.89 × 10¹¹ versus 0.03456 for the simulator. The reported moments include the extreme rollouts. In these runs a small slow tail coexisted with severe speed overshoot.
- The comparison matches optimizer updates and training data. The generated-context passes add training compute. Both comparators use K=3 for training-time context generation, so the K=64 result measures how those same trained checkpoints behave with a finer inference sampler.

## Held-out results

All entries are mean ± sample SD over the three seeds. Each seed contributes 32,768 member-ball displacements per rollout horizon. CRPS is in position coordinate units. The deficit is signed, with positive values indicating slower motion.

| Euler steps | Arm | h8 tail (%) | h16 tail (%) | h24 tail (%) | h24 speed deficit (%) | h24 coordinate CRPS | One-step inflow (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | flow | 20.37 ± 1.01 | 35.06 ± 1.26 | 48.52 ± 1.75 | 42.38 ± 1.85 | 0.14353 ± 0.00238 | 2.50 ± 0.21 |
| 3 | S | 11.76 ± 0.78 | 12.75 ± 0.78 | 12.79 ± 0.72 | 4.92 ± 6.03 | 0.14160 ± 0.00138 | 5.13 ± 0.25 |
| 3 | R | 11.52 ± 0.61 | 11.49 ± 0.84 | 11.47 ± 0.71 | -49.26 ± 1.75 | 0.18244 ± 0.00270 | 10.26 ± 0.90 |
| 64 | flow | 12.43 ± 1.01 | 18.00 ± 1.77 | 22.23 ± 2.27 | 10.06 ± 5.10 | 0.13272 ± 0.00172 | 1.40 ± 0.26 |
| 64 | S | 5.75 ± 0.13 | 4.57 ± 0.33 | 3.80 ± 0.30 | -1.2579e+04 ± 2.1140e+04 | 0.49221 ± 0.56582 | 3.96 ± 0.35 |
| 64 | R | 2.25 ± 0.15 | 1.41 ± 0.26 | 1.08 ± 0.41 | -8.5697e+14 ± 1.4843e+15 | 1.9657e+10 ± 3.4046e+10 | 3.55 ± 0.30 |

The simulator tail was 1.58 ± 0.24% at h8, 1.20 ± 0.24% at h16, and 1.73 ± 0.07% at h24. Its h24 mean speed was 0.03447 ± 0.00011. None of the 4,822 eligible simulator successors entered the slow bin.

### Paired differences from the saved flow

Each cell is the mean ± sample SD of the paired difference across seeds. Differences between percentages are in percentage points. A large negative signed deficit corresponds to speed overshoot.

| Euler steps | Arm | h8 tail (pp) | h16 tail (pp) | h24 tail (pp) | h24 speed deficit (pp) | h24 coordinate CRPS | One-step inflow (pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | S | -8.60 ± 0.25 | -22.31 ± 0.49 | -35.74 ± 1.12 | -37.46 ± 6.01 | -0.00193 ± 0.00160 | 2.64 ± 0.43 |
| 3 | R | -8.85 ± 0.87 | -23.57 ± 1.59 | -37.05 ± 1.94 | -91.64 ± 2.63 | 0.03891 ± 0.00467 | 7.77 ± 1.11 |
| 64 | S | -6.67 ± 0.92 | -13.43 ± 1.55 | -18.43 ± 2.07 | -1.2589e+04 ± 2.1135e+04 | 0.35949 ± 0.56712 | 2.55 ± 0.41 |
| 64 | R | -10.18 ± 0.90 | -16.59 ± 1.54 | -21.15 ± 1.92 | -8.5697e+14 ± 1.4843e+15 | 1.9657e+10 ± 3.4046e+10 | 2.15 ± 0.08 |

### Per-seed measurements

| Euler steps | Arm | Seed | h8 tail (%) | h16 tail (%) | h24 tail (%) | h24 speed deficit (%) | h24 coordinate CRPS | One-step inflow (%) | Slow draws / eligible draws |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | flow | 1 | 21.38 | 36.13 | 50.12 | 44.46 | 0.14626 | 2.46 | 642 / 26128 |
| 3 | flow | 2 | 19.36 | 33.68 | 46.64 | 40.91 | 0.14244 | 2.31 | 590 / 25536 |
| 3 | flow | 3 | 20.36 | 35.36 | 48.82 | 41.77 | 0.14189 | 2.72 | 694 / 25488 |
| 3 | S | 1 | 12.60 | 13.47 | 13.58 | 7.64 | 0.14269 | 5.36 | 1401 / 26128 |
| 3 | S | 2 | 11.05 | 11.93 | 12.18 | 9.11 | 0.14208 | 5.17 | 1320 / 25536 |
| 3 | S | 3 | 11.65 | 12.85 | 12.59 | -2.00 | 0.14004 | 4.87 | 1240 / 25488 |
| 3 | R | 1 | 12.14 | 12.05 | 11.94 | -48.92 | 0.18004 | 10.65 | 2783 / 26128 |
| 3 | R | 2 | 11.52 | 11.89 | 11.83 | -47.71 | 0.18537 | 10.91 | 2785 / 25536 |
| 3 | R | 3 | 10.91 | 10.53 | 10.65 | -51.15 | 0.18191 | 9.23 | 2353 / 25488 |
| 64 | flow | 1 | 12.91 | 19.26 | 23.51 | 14.18 | 0.13459 | 1.17 | 306 / 26128 |
| 64 | flow | 2 | 13.11 | 18.76 | 23.58 | 11.64 | 0.13237 | 1.35 | 344 / 25536 |
| 64 | flow | 3 | 11.27 | 15.98 | 19.61 | 4.36 | 0.13119 | 1.69 | 431 / 25488 |
| 64 | S | 1 | 5.90 | 4.53 | 3.72 | -587.43 | 0.17902 | 3.65 | 953 / 26128 |
| 64 | S | 2 | 5.73 | 4.92 | 4.13 | -161.50 | 0.15222 | 4.34 | 1109 / 25536 |
| 64 | S | 3 | 5.64 | 4.26 | 3.56 | -3.6989e+04 | 1.14538 | 3.88 | 989 / 25488 |
| 64 | R | 1 | 2.41 | 1.68 | 1.48 | -1.8999e+08 | 5.5987e+03 | 3.34 | 873 / 26128 |
| 64 | R | 2 | 2.23 | 1.38 | 1.10 | -1.3403e+05 | 8.55347 | 3.41 | 871 / 25536 |
| 64 | R | 3 | 2.10 | 1.17 | 0.66 | -2.5709e+15 | 5.8970e+10 | 3.90 | 994 / 25488 |

### Verification

The K=64 saved-flow results reproduce Gate 6's per-seed h24 deficits and CRPS and its pooled slow tails to reported precision. The same runs reproduce Gate 7's 1,081 slow draws out of 77,152 eligible model draws. All arms and K values reproduce the same simulator summaries within each seed. The baseline checkpoint hashes match their pre-run values.


## Reproduction

From the repository root, with `venv/bin/python` and the three Gate 5 checkpoints available, run the training jobs in an output workspace where the six Gate 8 checkpoint names are free. Run the two evaluation settings against the resulting checkpoints and the saved flow. Each invocation emits JSON lines to standard output. All measured training and evaluation invocations in this run finished within 159 seconds.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=

for arm in S R; do
  for seed in 1 2 3; do
    timeout 570s venv/bin/python -B -u src/codex_gate8.py --train "$arm" --seed "$seed" &
  done
done
wait

for k in 3 64; do
  for arm in flow S R; do
    for seed in 1 2 3; do
      timeout 570s venv/bin/python -B -u src/codex_gate8.py --evaluate "$arm" --seed "$seed" --k "$k" &
    done
  done
  wait
done
```
