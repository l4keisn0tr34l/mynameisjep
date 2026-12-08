# DONE_9b: JOB_9b (synthetic-batch timing of the LeWM training step on the RTX 3060 Ti 8 GB). Nothing downloaded; GPU was otherwise idle (1.1 GB baseline used).
Script/results: results/pc/job9b/timing.py, timing.json. Run after JOB_10 finished.
## What was built (MEASURED setup)
JOB_7 venv (torch 2.8.0+cu126, transformers 4.57.6; nothing installed). Model built as train.py does: encoder = transformers ViTModel, config written out by me because stable_pretraining is not installed and vit_hf('tiny') could not be read: hidden 192, 12 layers, 3 heads, mlp 768, patch 14, image 224, qkv_bias True (DeiT-tiny; UNCONFIRMED against stable_pretraining); predictor ARPredictor(num_frames 3, depth 6, heads 16, mlp 2048, dim_head 64, dropout 0.1), Embedder(10 -> 192), projector and pred_proj MLP(192->2048->192, BatchNorm1d), SIGReg(17 knots, 1024 proj, weight 0.09), loss = pred_loss + 0.09 * sigreg_loss exactly as lejepa_forward, bf16 autocast, AdamW lr 5e-5 wd 1e-3, grad-clip 1.0. Synthetic batches: pixels B x 4 x 3 x 224 x 224 random normal, action B x 4 x 10 (frameskip 5 x action_dim 2). Parameters: total and encoder counts in timing.json. Median of 50 steps after 10 warmup; dataloader and HDF5 decoding are NOT included.
## Measurements
| B | median s/step | p10-p90 | peak allocated | peak reserved | samples/s |
|---|---|---|---|---|---|
| 128 (repo default) | 4.58 | 4.51-5.31 | 13.3 GB | 14.2 GB | 28 |
| 64 | 0.273 | 0.261-0.292 | 6.82 GB | 7.21 GB | 235 |
| 32 | 0.150 | 0.146-0.156 | 3.57 GB | 3.80 GB | 213 |
| 16 | 0.107 | 0.085-0.117 | 1.96 GB | 2.42 GB | 150 |
**Largest B that truly fits in the 8 GB card: 64** (6.8 GB allocated, 7.2 GB reserved; runs at 0.27 s/step). B=128 did not raise an OOM but its 13.3 GB peak exceeds the 8 GB of VRAM, so the CUDA driver spilled into host memory (WSL/Windows shared-memory fallback); its 4.6 s/step is 17x slower per step and not a usable setting. Note B=64 leaves about 0.8 GB headroom, and the Windows display/other processes use about 1.1 GB, so it is tight.
## Projection (PROJECTED, not measured)
The dataset's window count is unknown to me (the HF repo exposes only the 13.1 GB compressed file and a 136-byte README; I did not download). Compute-only throughput at B=64 is about 235 samples/s, so wall hours for the paper recipe (100 epochs, per the repo config) = N_windows x 100 / 235 / 3600. Examples: 100k windows per epoch -> about 11.8 h; 500k -> about 59 h; 1M -> about 118 h. Dataloader/decoding overhead would add to this (not measured here). Larger-batch recipes (B=128, the repo default) need a >=16 GB GPU or gradient accumulation (2 x 64, about 0.55 s per 128 samples, assuming accumulation is equivalent for this loss; SIGReg and BatchNorm statistics depend on batch size, so it is not identical).
## Free space
`df -h /mnt/c`: C: 806 GB size, 762 GB used, 45 GB free (95%).
