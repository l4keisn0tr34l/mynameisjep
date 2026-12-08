# DONE_11: JOB_11 (simulator reference ensemble on test2): **Step 1 replay gate FAILED; stopped, Step 2 not run** (per job: no alternative resets)
Artifacts: results/pc/job11/ (job11.py, merge.py, run.sh, step1_gate.json, step1_replay.npz with per-anchor replay and recorded block xy, logs). Conventions identical to JOB_7 (offset-0 action alignment, zero block velocity, env seed 0, agent velocity as recorded); 3 processes over anchors.

## Step 1 (unperturbed replay, 3139 anchors from 400 episodes; early-contact 1647 = 52.5%)
Block xy error (mean / median / p90, px):
| subset | h=5 | h=10 | h=15 |
|---|---|---|---|
| all | 1.42 / 0.61 / 2.18 | 2.48 / 0.93 / 4.38 | **3.41 / 1.06 / 5.08** |
| early-contact | 1.56 / 0.59 / 2.34 | 2.36 / 0.82 / 4.30 | 2.95 / 0.86 / 4.93 |
| late | 1.27 / 0.65 / 2.11 | 2.61 / 1.15 / 4.40 | 3.91 / 1.37 / 5.15 |
Gate: h=15 mean <= 2.5 AND p90 <= 8. The p90 (5.08) passes, the **mean (3.41) fails -> FAIL**. The median is 1.06 px (comparable to JOB_7's 0.71 on test1); the mean is pulled up by a heavy tail (mean/median 3.2x vs 1.5x in JOB_7). On test1 (256 anchors from 32 episodes) the same replay gave mean 1.10.

## What this suggests (speculation, not tested)
A minority of anchors diverge strongly under the zero-block-velocity reset (chaotic contact, or anchors where the block is already moving at row t, which the recorded state cannot express); test2 has 12x more anchors and episodes so it samples that tail better than test1. I did not diagnose per-anchor causes (no alternative resets allowed). The per-anchor errors are in step1_replay.npz (`err`, (3139,3)) if you want to look, e.g. error versus block speed at row t.

## Time and errors
Step 1 took about 2 min on 3 processes. Step 2 was not run (processes exited on the failed gate). Note: run.sh still wrote DONE_FLAG and the 'final' merge step printed an error because the sigma parts do not exist; that is expected after the stop, not a defect in the data. JOB_10 (GPU) was running concurrently and is unaffected.
