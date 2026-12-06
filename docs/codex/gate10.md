# Gate 10 · Prior art for step-count-robust tail calibration

## Problem and reference evaluation

The learned flow x-prediction sampler leaks displacement mass below 0.02. The simulator produced zero such successors in 4,822 eligible true interior contexts. At K=64, the saved flow produced 1,081/77,152 slow draws (1.40%), 1,008 of them straight. Gate 9 traced this to a small norm shortfall distributed along the learned denoising trajectory. The full oracle cleared the affected draws, while an oracle patch confined to the peak-error interval reduced overall inflow only from 1.401% to 1.297%. [Gate 7](gate7.md), [Gate 9](gate9.md)

The h24 simulator tail is 1.73% because the long-horizon metric includes contexts outside the true interior cohort. In Gate 8, the saved flow's h24 tail was 48.52% at K=3 and 22.23% at K=64. Random switching trained with K=3 reduced its h24 tail to 12.79% at K=3, while one-step inflow rose from 2.50% to 5.13%. At K=64, switching reduced the h24 tail to 3.80% while causing speed overshoot and worse CRPS on all three seeds. The short self-rollout arm reached a 1.08% h24 tail at K=64 alongside severe overshoot, including one unstable seed. A tail threshold alone would accept that arm. [Gate 8](gate8.md), [project report](../05_report.md)

