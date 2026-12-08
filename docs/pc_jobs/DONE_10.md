# DONE_10: JOB_10 (shortcut-forcing head, 100k updates, `src/sf_train.py sf --updates 100000 --out sf_matched`, unchanged): finished, no errors
Setup: pool + official_init.pt copied as specified; JOB_7 venv (einops already installed, nothing else installed); smoke printed 'official tensors loaded: 96 of 96' and finished, smoke files deleted.
- Speed: 50.4 s per 1000 updates over the first 5k (0.050 s/update); total wall time 4882 s = 81.4 min (steady throughout, concurrent with 3 CPU processes of JOB_11b).
- GPU memory: about 2.0 GB total on the card as sampled by nvidia-smi during the run (includes about 1.1 GB used by other processes/WSL at idle); torch max_memory_allocated was not logged (script unchanged).
- val_sample_mse (normalised residual MSE of one sample vs true next latent) every 10k updates, K=1 / K=4:
| updates | K=1 | K=4 |
|---|---|---|
| 1k | 0.0475 | 0.0450 |
| 10k | 0.1183 | 0.0493 |
| 20k | 0.1000 | 0.0490 |
| 30k | 0.0925 | 0.0483 |
| 40k | 0.0809 | 0.0439 |
| 50k | 0.0777 | 0.0447 |
| 60k | 0.0699 | 0.0421 |
| 70k | 0.0681 | 0.0414 |
| 80k | 0.0671 | 0.0416 |
| 90k | 0.0668 | 0.0387 |
| 100k | 0.0674 | 0.0397 |
Observation (descriptive): K=4 is flat to slightly improving (0.045 -> 0.040); K=1 rose from 0.048 at the official-init start to 0.12 at 10k and then recovered to 0.067. The smoke run showed ~0.046 at the start, not the ~0.94 the job text mentioned (official init is already informative). I do not interpret this further.
- Checkpoint: results/pc/job10/sf_matched_last.pt (47.5 MB, under the 95 MB limit, so not split; also sf_matched_ckpt.pt identical at the end) force-added with sf_train.log. Originals remain in ~/ext_repos/lewm_cache/heads/.
