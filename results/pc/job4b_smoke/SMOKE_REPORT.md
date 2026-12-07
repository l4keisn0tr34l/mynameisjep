# JOB_4b smoke (Breakout), run on PC RTX 3060 Ti, probe_sha256 78ade646...
- collect smoke: exit 0, 28.6 s wall. score smoke chunk 4: exit 0, 125 s wall, 17,916 NFE (~7.0 ms/NFE incl. overhead => ~143 NFE/s), torch peak alloc 180.7 MB / reserved 205.5 MB, nvidia-smi peak total 1622 MiB (1237 MiB baseline is Windows).
- score smoke chunk 1 (own root results/pc/job4b_smoke_c1, same collection seed 32004): exit 0, 494 s wall (3.9x slower), nvidia-smi peak 1578 MiB. Test-curve max |difference| chunk4 vs chunk1 = 3.7e-4 on values up to 1.4e-3 (summary.json test_curves; float batching nondeterminism; not interpreted). nfe_sum equal (17,916).
- Chosen chunk for full scoring: 4. Extrapolation: prereg budget ~0.6M NFE/game x ~7 ms = ~70 min/game scoring, ~3.5 h for 3 games + collection.
- Versions: torch 2.4.1, numpy 1.26.0, gymnasium 0.29.1, ale-py 0.9.0, opencv 4.10.0.84, hydra-core 1.3.0, Python 3.12.3. ROM sha256 Breakout 376323f051c3c373c887fd83abead39d87d844ff283d435f4addbfc1710c6fd5 (from the ale-py 0.9.0 wheel).
- Smoke has no palette: tracker_validation empty (expected). Integrity gates inside the script passed (exit 0).
