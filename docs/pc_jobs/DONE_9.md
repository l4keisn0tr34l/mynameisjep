# DONE_9: JOB_9 (LeWM training feasibility on PushT): STOPPED at step 2 per the job's own rule (download > 10 GB). Nothing was downloaded or trained.

## Step 1: what the repo prescribes (read from ~/ext_repos/LeWorldModel @ b698c70: train.py, config/train/lewm.yaml, config/train/data/pusht.yaml, README)
| item | value |
|---|---|
| dataset | `pusht_expert_train` (HDF5, `$STABLEWM_HOME/pusht_expert_train.h5`), HF dataset `quentinll/lewm-pusht` |
| download size (HF metadata) | **`pusht_expert_train.h5.zst` = 13,136,247,974 bytes (13.1 GB compressed)**; decompressed size not stated (expected larger; unknown until extracted) |
| keys / sampling | pixels, action, proprio, state; frameskip 5; num_steps = history 3 + num_preds 1 = 4 frames per sample; 90/10 train/val random split (seed 3072) |
| image size | 224 (patch 14), ViT 'tiny' encoder from scratch (`stable_pretraining.backbone.utils.vit_hf`), embed_dim 192 |
| predictor | ARPredictor, depth 6, 16 heads, mlp_dim 2048, dim_head 64, dropout 0.1; projector and pred_proj MLPs (hidden 2048, BatchNorm1d); SIGReg weight 0.09 (17 knots, 1024 projections) |
| optimisation | AdamW lr 5e-5, wd 1e-3, LinearWarmupCosineAnnealingLR (per epoch), bf16, grad clip 1.0 |
| batch size / loader | 128; 6 workers, persistent, prefetch 3, pin_memory |
| default epochs | **100** (`trainer.max_epochs`) |
| logging | wandb enabled by default (needs `wandb.enabled=False` override; config override only) |
| GPU memory expectation | not stated in repo; not measured |
| dependencies | repo needs `stable-pretraining`, `lightning`, `hydra`, `h5py`-based `swm.data.HDF5Dataset`. The JOB_7 venv (~/ext_repos/job7/venv) has hydra-core 1.3.8 and stable-worldmodel 0.1.1 (the pinned commit) but **not** `stable_pretraining` (ModuleNotFoundError); lightning not present. README asks Python 3.10 and `stable-worldmodel[train,env]`. I did not install anything. |

## Step 2: stopped
JOB_9 says: if the download is >10 GB, stop and report size first. It is 13.1 GB compressed. With the decompressed file (size unknown, likely several times larger), the 15 GB extra-disk cap would also very probably be exceeded (the cap and the 13.1 GB download alone leave no room for extraction plus a venv with torch). CORRECTION (added later): the 926 GB figure is the WSL virtual-disk ceiling, not real space; `df /mnt/c` shows C: has about 45 GB free. Per PLAN_UPDATE rules (never below 15 GB real free; no dataset >2 GB without asking) the download needs an explicit user decision and a stream-decompress with a free-space guard.

## What I need to continue (decision requested)
1. Authorize the download (13.1 GB) plus decompression (unknown, plan for up to ~50 GB until measured) and a training venv (~8 GB incl. stable-pretraining, lightning, torch); this exceeds the 15 GB cap in the job text.
2. Alternatively a measurement without the full data: I can time the model and loss with synthetic random batches shaped like the real ones (B x 4 frames x 3 x 224 x 224, 5x2 action chunks) in a new venv for seconds/step and peak GPU memory (largest batch fitting in 8 GB), but that would exclude the dataloader/HDF5 time share and the true epoch length (frames in the dataset), so it would be a partial answer. I did not do this because JOB_9 asks for real measurements with the repo's data; say if you want it.

## Time
About 10 minutes (reading the repo and querying HF metadata). No errors.
