# Code changes (JOB_4b)
1. src/diamond_probe_v2.py = copy of src/diamond_probe.py plus `--root-seed` (default 32004; sets module-global ROOT_SEED before any seeding). Reason: AMENDMENT 1 requires a new seed namespace for fresh Breakout calibration games without invalidating the manifests of the other games (they keep using the unmodified src/diamond_probe.py). Diff:
```
1042a1043
>     parser.add_argument("--root-seed", type=int, default=32004, help="AMENDMENT 1: new seed namespace for fresh calibration games")
1043a1045,1046
>     global ROOT_SEED
>     ROOT_SEED = args.root_seed
```
