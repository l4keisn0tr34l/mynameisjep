# Gate 7 · Can one-step transition rates predict the rollout slow tail?

## Design recorded before inference

Use the three saved Gate 5 checkpoints on CPU at K=64. Use the Gate 6 evaluation paths, offsets and Gaussian stream, with 1,024 paths and 16 model members per seed. A speed is the Euclidean distance between consecutive positions. The slow state is speed below 0.02.

Measure teacher-forced inflow at the starting true contexts for each seed. Require incoming speed in [0.02, 0.05] and current wall clearance greater than 0.05 + 10⁻⁶, so the entire range of simulator step lengths fits inside the box. Compare the 16 flow draws with the realized simulator successor on each context. Split each source by whether the angle between its displacement and the incoming observed displacement exceeds 30°. Report the slow fraction within each angular group and the share of slow samples contributed by turns.

For each rollout step, count transitions among speeds below 0.02, in [0.02, 0.05], and above 0.05. Report flux in both directions between slow and in-support speeds, and the additional transitions involving speeds above 0.05. Report conditional probabilities using the corresponding incoming counts. The two-state chain merges the latter two bins into the non-slow state.

Initialize both chains at the observed tail mass of the true starting contexts, pooled across seeds. Iterate $p_{h+1} = (1-b)p_h + a(1-p_h)$ with constant rates. Both use the pooled rollout recovery probability $b = P(\mathrm{non-slow}_{h+1} \mid \mathrm{slow}_h)$. The first uses the teacher-forced interior model rate for $a$. The second uses the pooled rollout probability of entering the tail from any non-slow state. Pool transition counts across all 24 steps and all seeds before dividing. The first chain tests transfer of the measured one-step inflow given observed recovery. The second is a fitted rollout comparison. Compare each at h8, h16 and h24. The brief's h24 criterion is an absolute relative error of about 20% against the measured rollout tail mass.

## One-step interior inflow

| Source | Outgoing direction | Samples | Below 0.02 | Slow fraction |
| --- | --- | ---: | ---: | ---: |
| Flow | Straight (≤30°) | 74,289 | 1,008 | 1.36% |
| Flow | Turning (>30°) | 2,863 | 73 | 2.55% |
| Flow | All | 77,152 | 1,081 | 1.40% |
| Simulator | Straight (≤30°) | 4,614 | 0 | 0.00% |
| Simulator | Turning (>30°) | 208 | 0 | 0.00% |
| Simulator | All | 4,822 | 0 | 0.00% |

The model entered the slow bin on 1.40% of one-step draws from true interior contexts. The simulator had zero slow displacements across 4,822 eligible successors. Turning draws were 3.71% of flow samples and contributed 6.75% of the flow's slow entries. Their conditional risk was about 1.9 times that of straight draws.

## Rollout flux

Each step pools 98,304 member-ball transitions. Cells show transition count and probability conditional on the source bin at the start of that step. A dash marks an empty source bin. Net slow entries equal all entries minus all exits and agree exactly with the observed change in the slow count at each step.

| Step | In-support → slow | Slow → in-support | Above 0.05 → slow | Slow → above 0.05 | Net slow entries |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,140 / 3.24% | 1,214 / 86.22% | 0 / — | 81 / 5.75% | +1,845 |
| 2 | 3,086 / 3.29% | 1,050 / 32.28% | 0 / 0.00% | 70 / 2.15% | +1,966 |
| 3 | 3,211 / 3.53% | 1,477 / 28.30% | 31 / 1.49% | 110 / 2.11% | +1,655 |
| 4 | 3,229 / 3.64% | 1,610 / 23.42% | 37 / 1.38% | 141 / 2.05% | +1,515 |
| 5 | 2,805 / 3.24% | 1,600 / 19.07% | 15 / 0.46% | 132 / 1.57% | +1,088 |
| 6 | 2,866 / 3.37% | 1,547 / 16.32% | 30 / 0.77% | 124 / 1.31% | +1,225 |
| 7 | 2,633 / 3.17% | 1,686 / 15.75% | 30 / 0.67% | 113 / 1.06% | +864 |
| 8 | 2,384 / 2.92% | 1,622 / 14.02% | 18 / 0.36% | 129 / 1.12% | +651 |
| 9 | 2,401 / 2.97% | 1,490 / 12.20% | 31 / 0.59% | 111 / 0.91% | +831 |
| 10 | 2,255 / 2.84% | 1,512 / 11.59% | 37 / 0.65% | 117 / 0.90% | +663 |
| 11 | 2,431 / 3.10% | 1,449 / 10.57% | 45 / 0.73% | 120 / 0.88% | +907 |
| 12 | 2,402 / 3.11% | 1,603 / 10.97% | 101 / 1.56% | 125 / 0.86% | +775 |
| 13 | 2,202 / 2.89% | 1,687 / 10.96% | 60 / 0.89% | 122 / 0.79% | +453 |
| 14 | 2,231 / 2.96% | 1,527 / 9.64% | 83 / 1.17% | 120 / 0.76% | +667 |
| 15 | 2,282 / 3.06% | 1,662 / 10.06% | 69 / 0.96% | 120 / 0.73% | +569 |
| 16 | 2,231 / 3.02% | 1,595 / 9.34% | 89 / 1.21% | 113 / 0.66% | +612 |
| 17 | 2,183 / 2.98% | 1,632 / 9.22% | 113 / 1.53% | 124 / 0.70% | +540 |
| 18 | 2,165 / 2.98% | 1,663 / 9.12% | 74 / 1.00% | 116 / 0.64% | +460 |
| 19 | 2,106 / 2.92% | 1,566 / 8.38% | 77 / 1.02% | 103 / 0.55% | +514 |
| 20 | 2,070 / 2.89% | 1,581 / 8.23% | 89 / 1.18% | 110 / 0.57% | +468 |
| 21 | 2,053 / 2.89% | 1,514 / 7.69% | 99 / 1.29% | 112 / 0.57% | +526 |
| 22 | 2,025 / 2.87% | 1,532 / 7.58% | 85 / 1.11% | 102 / 0.50% | +476 |
| 23 | 2,011 / 2.88% | 1,504 / 7.27% | 67 / 0.86% | 107 / 0.52% | +467 |
| 24 | 2,106 / 3.04% | 1,402 / 6.63% | 106 / 1.36% | 100 / 0.47% | +710 |
| Pooled | 58,508 / 3.09% | 36,725 / 11.10% | 1,386 / 1.02% | 2,722 / 0.82% | +20,447 |

In-support speeds supplied 58,508 of 59,894 slow entries (97.69%). There were 39,447 exits to non-slow speeds, and entries exceeded exits at all 24 steps. The overall non-slow → slow probability was 2.95%. Within the physical speed range it was 3.09%. The slow → non-slow probability averaged 11.92% across slow inputs and fell from 91.97% at step 1 to 15.14% at step 8 and 7.10% at step 24. At step 24 there were 2,212 entries and 1,502 exits.

## Two-state predictions

Both chains start at 1.43% slow mass and use 11.92% recovery. The inflow probabilities are 1.40% from true interior contexts and 2.95% from rollout non-slow contexts. Relative error is the absolute forecast error divided by measured rollout tail mass.

| Horizon | Measured rollout | Simulator | True-context inflow prediction | Relative error | Rollout inflow prediction | Relative error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h8 | 12.43% | 1.58% | 7.62% | 38.67% | 14.77% | 18.86% |
| h16 | 18.00% | 1.20% | 9.59% | 46.70% | 18.45% | 2.50% |
| h24 | 22.23% | 1.73% | 10.22% | 54.02% | 19.46% | 12.45% |

**The true-context prediction misses the preregistered h24 criterion.** With rollout recovery supplied, it predicts 10.22% slow mass against the measured 22.23%, a 54.02% relative error. The chain using rollout-measured inflow meets the numerical criterion at 12.45% relative error. Its rates include the same rollout steps used in the comparison, and its remaining h24 underestimate is consistent with recovery falling late in the rollout.

## Preregistered decisions

- **Turning and mode interpolation.** Straight draws accounted for 93.25% of the flow’s slow entries. The preregistered signature of mode interpolation at stochastic branch points, a concentration of entries in turning draws, was absent. Aithal et al. (NeurIPS 2024) studied how diffusion models generate out-of-support samples through interpolation between data modes. Their experiments include one- and two-dimensional Gaussian mixtures, synthetic shape images, and generated hand images with extra or missing fingers. [Aithal et al., *Understanding Hallucinations in Diffusion Models through Mode Interpolation*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f29369d192b13184b65c6d2515474d78-Abstract-Conference.html)
- **Inflow and recovery.** In-range inputs supplied almost all entries, and substantial outflow coexisted with net accumulation at every step. The one-step interior defect calls for reducing slow mass generated from true contexts. Self-rollout training aimed only at recovery is unlikely to fix that source. Recovery was weak by h24 at 7.10% per slow input, so self-rollout training is a relevant comparator for late tail persistence.

## Reproduction

Run `venv/bin/python -B src/codex_gate7.py` from the repository root. The script emits the one-step counts, each seed's per-step transition counts, and the pooled predictions. The first-step slow counts in the one-step probe matched the first rollout step for each seed. The measured h24 tail reproduced 22.23%, and the two forecast curves matched the closed-form two-state solution.
