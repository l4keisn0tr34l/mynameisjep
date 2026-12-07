# DONE_3: re-evaluation of seeds 1,2 with corrected evaluator (no training)
- `git pull --no-rebase origin main` (merge; heads.py as on main), then `src/reeval_seed.sh 1; src/reeval_seed.sh 2` (script unedited; uses best-val det_s$S/detres_s$S as written).
- Wall time 465 s total for both seeds (~4 min each). GPU only; no errors (0 tracebacks). transformers==4.57.6.
- Outputs: results/pc/job3/heads_pc_s{1,2}_v2.json, eval_s{1,2}_v2.log. Original JOB_1 outputs (old evaluator) kept in results/pc/job1/.
- Not interpreted.
- Deviation: none. Real free space on C: 71 GB (df /mnt/c).
