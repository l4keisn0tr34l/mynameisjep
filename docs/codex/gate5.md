# Brief 5 · Wall contact and exposure

## Design

This CPU analysis reuses Gate 2's plain flow, held-out paths, offsets and initial Gaussian streams. Each seed has 1,024 two-ball paths and 16 ensemble members. Seed 1 uses the saved Gate 1 checkpoint. The earlier Gate 2 runner trained seeds 2 and 3 in memory and saved neither. No other copies were found in the workspace or among the prior run checkpoints. The missing models use the saved seed-1 update count and the unchanged plain-flow training function. All three checkpoints are retained in the ignored `ckpt/` directory.

The decision follows the brief's preregistered rules. Concentration among bounced balls and post-clip contexts supports a clipping artifact. A deficit on never-contact balls together with a larger one-step deficit from matched self-generated contexts supports exposure bias. Other outcomes are inconclusive.
