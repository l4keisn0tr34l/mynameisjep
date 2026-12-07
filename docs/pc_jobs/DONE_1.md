# DONE_1: seed replication (seeds 1 and 2) on PC (RTX 3060 Ti 8 GB, WSL2)
Status: both seeds finished; results in results/pc/job1/ (heads_pc_s{1,2}.json, aleatoric_s{1,2}.json, logs). Not interpreted against the criteria here.
- src/heads.py last commit: 799afa897b6d06705192c6db810089589a753178 (results/pc/job1/heads_commit.txt). Code and criteria unchanged.
## Commands
- `src/run_heads_seed.sh 1`, then `src/run_heads_seed.sh 2` (nohup, one at a time). Seed 1 eval was rerun by hand (see deviations):
  `venv_gpu/bin/python -I -B -u src/heads.py eval --det det_s1 detc_s1_last detr_s1_last detres_s1_last --flow flow_s1 --tag pc_s1`
## Wall time (approx)
- Seed 1: ~73 min training + ~10 min eval/aleatoric; seed 2 ~73 min total (see start_s*.txt). GPU 2 GB used, ~65% util; disk free 945 GB.
## Val one-step MSE at end (s1 / s2)
det 0.0094/0.0093, flow 0.0496/0.0503, detres 0.0550/0.0560, detc 0.0086/0.0085, detr 0.0934/0.0904.
## Deviations / errors
1. Setup: ensurepip missing; user installed python3.12-venv. Created ~/ext_repos/lewm_cache/heads manually (smoke save failed without it).
2. Seed 1 eval FAILED first time (my env had transformers 5.26.0; laptop used 4.57.6). Verbatim start of error: `RuntimeError: Error(s) in loading state_dict for JEPA: Missing key(s) in state_dict: "encoder.layers.0.attention.q_proj.weight" ... Unexpected key(s): "encoder.encoder.layer.0.attention.attention.query.weight" ...` (full log: eval_s1_failed_transformers5.log). Fixed by `pip install transformers==4.57.6` (pip also warned: kernels 0.19.1 requires huggingface-hub>=1.32.0, have 0.36.2; unused). Seed 2 ran entirely with 4.57.6. Seed 1 training/aleatoric were done before the pin (they do not load the transformers encoder path; aleatoric succeeded).
3. The runner appended DONE_SEED_1 to progress.txt although seed-1 eval had failed (script does not check exit codes); corrected by a note line. Seed-1 eval was rerun by hand with the exact command above.
4. results/heads_aleatoric.json is overwritten per seed; per-seed copies are aleatoric_s{1,2}.json.
5. Extra: results/pc/job1/STATUS.md pushed periodically (status only).
