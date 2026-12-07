# Code changes (JOB_4b)
1. src/diamond_probe_v2.py = copy of src/diamond_probe.py plus `--root-seed` (default 32004; sets module-global ROOT_SEED before any seeding). Reason: AMENDMENT 1 requires a new seed namespace for fresh Breakout calibration games without invalidating the manifests of the other games (they keep using the unmodified src/diamond_probe.py). Diff:
```
1042a1043
>     parser.add_argument("--root-seed", type=int, default=32004, help="AMENDMENT 1: new seed namespace for fresh calibration games")
1043a1045,1046
>     global ROOT_SEED
>     ROOT_SEED = args.root_seed
```
2. src/diamond_probe_v2.py `Tracker`: an object's palette entry may now be a LIST of sub-rules (each with its own crop/colours/tolerance/area); accepted components from all sub-rules are pooled and the unique-component rule applies to the pool. A single-dict rule behaves exactly as before. Reason: Breakout v2 ball needs grey colours in the gap above the bricks and red colours below the top brick row (the ball takes the colour of the band it is in). Only used for the Breakout v2 retry.
3. NEW src/diamond_descriptive.py (AMENDMENT 1 item 5, DESCRIPTIVE only): section-D attribution arms and accumulation null with pixel MSE and actor-critic-encoder feature MSE instead of the physical loss; no tracker; imports the unchanged probe (same RNG keys, Forecast, anchors, bootstrap helpers). Additions: (a) Gram-matrix accumulation null, verified equal to probe.accumulation on random data (max abs diff 3.3e-16) because the bootstrap x lead x pixel array would need ~8 GB; (b) reference-stability uses the registered ratio condition only (no absolute 0.1 floor, which is in physical units); (c) competence flag = pixel-only skill check (free K=3 vs persistence and shuffled actions at h=8,16). Does not apply the 'fixable defect' rule.
