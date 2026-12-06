# Gate 20 — LeWM representation transfer on Diffusion Policy PushT

**FAILED (agent XY).** The best registered agent-position probe reached 14.89 simulator px RMSE against a 10 px threshold. Block XY and orientation both passed. The verdict applies to static decoding on the local Diffusion Policy replay.

## Protocol

The local checkpoint SHA-256 matches the release (`48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`). Reconstruct the full checkpoint on CPU with the `b698c70` checkout's `JEPA`, `ARPredictor`, `Embedder` and two `MLP` heads, and construct the HF ViT directly in place of the stable-pretraining factory. Use the earlier Brief 19a Blosc chunk decoder. Scale RGB by 255, apply ImageNet normalization and bilinearly resize from 96×96 to 224×224 with `align_corners=False` and antialiasing enabled. Save the frozen CLS-projector outputs in FP16, with FP32 forward inference. Proceed to the probes only after strict loading and finite-output checks. [ViT factory](https://github.com/galilai-group/stable-pretraining/blob/v0.1.8/stable_pretraining/backbone/utils.py#L56-L148) · [ImageNet constants](https://github.com/galilai-group/stable-pretraining/blob/v0.1.8/stable_pretraining/data/dataset_stats.py#L8) · [Resize transform](https://github.com/galilai-group/stable-pretraining/blob/v0.1.8/stable_pretraining/data/transforms.py#L548-L567)

The transfer uses the Diffusion Policy replay's 96×96 renderer and absolute 512-space action targets. The official PushT workflow uses 224×224 inputs and relative commands grouped in blocks of five. This experiment feeds the encoder RGB alone. Its targets are labels from the original replay, and its scope is static transfer.

The PCG64 seed 2001 permutes the 206 zero-indexed episodes into 144 fit, 31 validation and 31 test episodes. Use every frame in its assigned split. Standardize inputs using fit frames. Fit a joint six-output ridge with an unpenalized intercept and pick alpha from `{0.01, 0.1, 1, 10}` on validation with the plan's physical loss. Fit one two-hidden-layer 256-unit GELU MLP on the same frames with standardized targets, AdamW and a cosine learning rate from `1e-3` to `1e-5` over 160 epochs. Choose its epoch using the same validation loss. The fit-mean reference uses the two XY means and the circular mean of theta. XY RMSE is the root mean squared Euclidean error per frame in simulator pixels. Angle RMSE uses `atan2(sin, cos)` and residuals wrapped onto ±180°. Apply each gate threshold (10 px, 10 px and 10°) to the smaller test error from the registered ridge and MLP. Report both models in full.

For the distance reference, draw 2,000 random fit frames without replacement with PCG64 seed 2002. Compare other fit frames with test frames against the same bank, using raw Euclidean distance in latent space. Report per-dimension population standard deviations and the effective rank from the entropy of the normalized covariance eigenvalues. If a registered target fails, fit one stronger 3×512 GELU probe using the same splits and optimizer schedule stretched to 240 epochs, and compare latent 1-NN pose errors with random draws from the same local-render bank. The controls are diagnostic and leave the registered decision intact.

## Strict checkpoint load

Strict CPU load matched all 303 tensors with zero missing or unexpected keys and zero state-dict renames. The 18,042,672 saved values include 18,034,478 model parameters and 8,194 buffer values. The Hub `LeWM` and `Predictor` config targets map to checkout classes `JEPA` and `ARPredictor`. `Embedder` and both `MLP` heads also use the checkout source. The HF ViT uses 14-pixel patches, width 192, 12 layers, three heads and no pooler or mask token. All modules were frozen and in eval mode, including both BatchNorm heads. Versions were PyTorch 2.15.0+cu132, Transformers 4.57.6, einops 0.8.2 and NumPy 2.5.5.

## Replay encoding

Encoded all 25,650 RGB frames into finite 192-dimensional latents in 95.6 s on NVIDIA GeForce RTX 3050 Laptop GPU. The decoded RGB range was 65–255. The projector's BatchNorm mean, variance and batch counter were unchanged. The external FP16 cache is `/home/paprika/ext_repos/lewm_cache/gate20_pusht_latents_fp16.npy` (9,849,728 bytes). Minimum observed free space during encoding was 6.54 GiB.

## Registered probes

Split sizes were fit 144 episodes / 17,816 frames, val 31 episodes / 3,618 frames, test 31 episodes / 4,216 frames.

| Model | Agent XY RMSE (px) | Block XY RMSE (px) | Block orientation RMSE (°) |
|---|---:|---:|---:|
| Fit mean | 140.119 | 96.658 | 64.434 |
| Ridge (alpha 10) | 26.599 | 14.678 | 10.139 |
| MLP (epoch 46) | 14.888 | 9.184 | 9.070 |

## Latent reference

Across all 25,650 frames, effective rank was 89.68/192. The 192 population standard deviations were 0.7390–1.1617 (median 0.9993). The JSON lists all dimensions.

| Query against the 2,000 fit-frame bank | Frames | Mean | Std | P05 | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| Fit frames outside the bank | 15,816 | 3.8598 | 2.5967 | 0.6861 | 3.3167 | 8.8541 |
| Test frames from disjoint episodes | 4,216 | 8.0083 | 3.2522 | 3.0504 | 7.7810 | 13.7836 |

Use the test row as the real-latent distance reference for a bank built from different episodes. The fit query excludes the bank frames themselves and can still contain temporally adjacent frames from the same episode.

## Failure controls

| Control | Agent XY RMSE (px) | Block XY RMSE (px) | Block orientation RMSE (°) |
|---|---:|---:|---:|
| Stronger MLP (epoch 183) | 10.715 | 8.235 | 8.561 |
| Same-render latent 1-NN | 62.549 | 30.959 | 33.219 |
| Random frame from the same bank | 200.528 | 134.829 | 80.716 |

The stronger probe reduced agent-position error to 10.71 px, still above the gate. The latent neighbor was within both block thresholds on 37.4% of test frames. Random bank frames met both thresholds on 0.9%, showing that the embeddings carry block pose information within the local render distribution.

## Reproduction and verification

The MLPs used PyTorch seed 2001, shuffled batches of 512, and weight decay `1e-4`. The same-render control used PCG64 seed 2003 to draw one random bank frame per test frame. The result JSONs in `results/` record episode membership, probe selection, latent statistics, controls and the verdict.

An independent check reconstructed the episode split, ridge fit, mean baseline and covariance spectrum. It also re-encoded five replay frames on CPU, including both sides of an image-chunk boundary and the final frame. Their maximum absolute difference from the CUDA FP16 cache was 0.00168.

Run from the repository root with `OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv_gpu/bin/python -I -B -u src/codex_gate20.py`. The `analyze` stage reuses the completed external cache.
