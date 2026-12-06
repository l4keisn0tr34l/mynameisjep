# Gate 21 — Frozen LeWM on the PushT mirror

**Overall gate FAIL on the mirror.** The static ridge probe exceeded all three pose limits. The moving-block representation check, one-step predictor and free-running predictor at `h=5` and `h=10` met their registered criteria. **The exact official-archive gate remains INCONCLUSIVE.** The measured mirror has different counts from the paper and the original archive's pixels and action moments were unavailable for direct comparison.

## Steps 0–1 — Connectivity and provenance

**Step 0 PASS.** A shell HTTPS request to `huggingface.co` returned HTTP 200. The filesystem had 6.6 GiB free at startup.

**Step 1 PASS for mirror identity and measured compatibility.** The mirror is pinned to `ef7966e5f19b8fb1368ac6dab77a6cdd57696153`. Its card lists MIT, indexed Lance and Parquet viewer shards. It identifies the official source revision as `655cd446b9929369d7d406001da85c15d1457850`, archive SHA-256 `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318`, and converter revision `85d325cc77449c3889e52b03ee7e561cb2fc0383`. The publisher claims source validation for all numeric fields and episode boundaries, mean pixel MAE of 0.112 intensity levels on 145 frames, and exact Lance–Parquet agreement on 130 sampled rows including JPEG bytes. These are publisher claims. [Pinned mirror card](https://huggingface.co/datasets/fracapuano/lewm-pusht/blob/ef7966e5f19b8fb1368ac6dab77a6cdd57696153/README.md)

The card lists 18,685 episodes and 2,336,736 raw rows, versus roughly 20,000 episodes and 3.92 million rows in the plan's paper reference. Those are shortfalls of about 6.6% and 40.4%, respectively. The official archive's row count and action statistics require direct comparison. Mirror-only measurements are reference-distribution diagnostics with episodes held out from probe fitting. [Paper](https://arxiv.org/html/2603.19312)

The official Hub tree independently lists the same source archive checksum and 13,136,247,974 bytes. The pinned Lance version 40 reports 2,336,736 rows and exposes `episode_idx`/`step_idx` as int32, `action`/`proprio`/`state` as float32 vectors of widths 2/4/7, and `pixels` as binary. The card provides no numeric JPEG quality. Inspect its actual quantization tables against the pinned converter’s nominal quality 95 and verify sampling before using that setting. [Official archive metadata](https://huggingface.co/api/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850) · [Pinned Lance converter](https://github.com/galilai-group/stable-worldmodel/blob/85d325cc77449c3889e52b03ee7e561cb2fc0383/stable_worldmodel/data/formats/lance.py)

## Analysis choices recorded before inference

Use separate PCG64 generators seeded 1901 for selection and crop starts, 1902 for anchors and 1903 for climatology. For each horizon, sample 16 distinct fit episodes and one registered endpoint per sampled episode. Keep the same moving-block flag at each horizon, using the registered five-raw-step displacement from the anchor. Fit the ridge on every fifth crop frame starting at each crop's first frame and evaluate its static floor on all validation and test crop frames. Re-encode all test crop frames for a paired JPEG sensitivity check with the fixed ridge. Apply the physical thresholds to the same test frames. Use equal episode weighting and paired episode resamples throughout. Latent norms are descriptive because §5 supplies no threshold for that axis.

For Step 7 use Euclidean distance on the concatenated cached three-frame context and the scaled outgoing 10-vector. Report an equal-block-weight distance and a one-neighbor-per-fit-episode check as sensitivities to feature dimension and overlapping windows. Compare the RMS radius of the neighboring targets with RMS encoder JPEG shift, observed five-step latent displacement and official one-step error. Evaluate every one-step window in the test crops and give the same comparison on the registered forecast anchors. Treat the spread as descriptive given finite neighbor distances and potential history missing from the context.

## Steps 2–3 — Selected episodes and action scaling

**Step 2 PASS for mirror selection.** A scan of only `episode_idx` and `step_idx` recovered 18,685 contiguous episodes and 2,336,736 raw rows. The 86-frame minimum excludes 2,929 episodes (15.68% of the mirror), leaving 15,756 eligible. Lengths are 49–246 frames, with mean 125.06. The registered permutation selects 96 complete episodes / 12,638 rows. Fit has 48 episodes / 5,631 crop frames / 380 anchors, validation has 16 / 1,938 / 128, and test has 32 / 3,855 / 256. The manifest records each source row, episode ID, crop and anchor.

**Step 3 PASS for the mirror scaler.** The full projected action column contains 2,336,736 two-channel actions (18.69 MB of numeric payload). The official NaN-row exclusion removed zero rows. The population means are `[-0.007812564380, 0.006860687229]`, variances `[0.043458674726, 0.042744994507]`, and scales `[0.208467442845, 0.206748626374]`. Channel extrema are `[-1.494708, -1.465531]` and `[2.042670, 1.792057]`. The official archive's full action moments remain unverified. [Upstream evaluator](https://github.com/lucas-maes/le-wm/blob/main/eval.py)

## Step 4 — JPEG sensitivity

**PASS for measured sensitivity.** All 12,638 selected images were 224 × 224 RGB JPEGs with 4:2:0 chroma sampling and quantization tables matching Pillow's quality 95. The decoded range was 42–255. Re-encoding the 3,855 test crop frames at that quality gives the following FP32 encoder distances.

| Latent L2 comparison | Pairs | Mean | RMS | 95th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Mirror frame to same frame after one more JPEG encode | 3,855 | 0.1750 | 0.1861 | 0.2944 | 0.5228 |
| Adjacent observed frames | 3,823 | 1.2212 | 1.4385 | 2.6326 | 8.4150 |
| Observed frames five raw steps apart | 3,695 | 5.2184 | 5.8960 | 10.2207 | 18.6397 |

The mirror is **JPEG-reencoded, encoder-robust to within 0.523 latent L2 in the measured second-encode sample**, with mean shift equal to 14.3% of adjacent-frame displacement and 3.35% of five-frame displacement. The paired test measures robustness to one additional encode. Estimating the first-encode shift would require the original frames.

The fixed ridge's agent XY, block XY and angle RMSE changed from 42.63 px, 27.56 px and 26.52° to 42.68 px, 27.61 px and 26.67°. Moving-block skill changed from +54.66% to +55.18% (95% CI +27.37% to +72.60% after re-encoding). The probe-floor verdict remained FAIL.

## Step 5 — Frozen cache

**PASS.** The Gate 20 loader reconstructed the released checkpoint and strictly matched all 303 tensors with no missing or unexpected keys. The checkpoint checksum matched `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`. Encoding used FP32 on the RTX 3050 Laptop GPU and stored finite 192-dimensional embeddings in FP16. The encoder, projectors and predictor were frozen in evaluation mode. The encoder projector's BatchNorm buffers were unchanged. The minimum measured free space during encoding was 5.95 GiB.

The 7.5 MiB cache under `/home/paprika/ext_repos/lewm_cache/gate21/` contains the 96 complete episodes in `episodes/<id>.npz`, the `manifest.json` split and boundaries, `action_scaler.json`, `probe.npz` and the exact paths and resume command in `README.md`. The pipeline retrieved selected episode rows by pinned Lance row index with column projection for the full scans. The Step 1 connectivity and schema check also read one JPEG blob before selection.

## Step 6 — Registered gates on the mirror

**Input and sample validity PASS for the mirror.** All 32 test episodes supplied eight anchors. Moving anchors numbered 133 across 27 episodes. Static anchors numbered 123 across 29 episodes. Episodes can contribute to both strata. At 288 sampled frames, the blue agent centroid had a median error of 1.67 simulator px with the logged XY orientation, 176.81 px with inverted Y and 192.28 px after swapping XY. Proprio exactly matched the XY and velocity fields in `state`.

The official free-space controller reproduced the next agent position to within 0.001 px on all 5,412 checked transitions with the relative target `agent_xy[t] + 100 × action[t]`. Its median position error was 0.000010 px. The median errors with raw absolute actions, previous-row relative actions and next-row relative actions were 115.90, 2.76 and 2.68 px. The free-space check used agent–block distance above 100 px and 25 px wall clearance at both endpoints. The action blocks matched the upstream loader reshape exactly on the example from episode 9154 at anchor 17. Teacher forcing and free running at `h=1` agreed in FP32 with maximum difference 0.0. [PushT controller](https://github.com/galilai-group/stable-worldmodel/blob/85d325cc77449c3889e52b03ee7e561cb2fc0383/stable_worldmodel/envs/pusht/env.py) · [Upstream action grouping](https://github.com/galilai-group/stable-worldmodel/blob/85d325cc77449c3889e52b03ee7e561cb2fc0383/stable_worldmodel/data/dataset.py)

**Usable representation FAIL.** Validation selected ridge alpha 1 from the four registered values, using 1,144 fitting frames and 1,938 validation frames. On the 3,855 true test crop encodings, agent XY RMSE was 42.63 px, block XY RMSE was 27.56 px and angle RMSE was 26.52°. Each threshold was 10 in the respective unit. The moving-block subcriterion passed. The decoded five-step motion loss was 0.986 and the zero-motion loss was 2.174, giving +54.7% skill with a 95% CI of +25.3% to +72.8%. Static decoded motion loss was 0.224 with a zero-motion loss of 0.0080.

All rows below use the same 256 test anchors and give equal weight to episodes. Latent loss is per-dimension MSE. Physical loss uses the registered XY and wrapped-angle weights. `Observed floor` decodes the realized future image, and `state hold` uses the last recorded state directly. The JSON gives teacher and free-running losses and paired skill intervals for all, moving and static anchors, with matching latent, physical and block-only denominators.

| Horizon | Latent teacher | Latent free | Latent persistence | Latent climatology | Physical teacher | Physical free | Physical persistence | Physical climatology | Observed floor | State hold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00813 | 0.00813 | 0.14900 | 2.02227 | 9.008 | 9.008 | 17.172 | 217.256 | 8.845 | 7.107 |
| 2 | 0.00773 | 0.02091 | 0.47525 | 1.97652 | 7.507 | 7.638 | 30.604 | 231.848 | 7.575 | 22.743 |
| 5 | 0.00699 | 0.08515 | 1.40261 | 1.98155 | 5.591 | 7.716 | 73.649 | 174.505 | 5.655 | 73.033 |
| 8 | 0.00628 | 0.16428 | 1.76294 | 1.93862 | 5.796 | 10.418 | 101.880 | 151.293 | 5.475 | 106.018 |
| 10 | 0.00645 | 0.21900 | 1.83221 | 1.98263 | 6.185 | 12.101 | 117.388 | 116.307 | 5.759 | 123.473 |
| 15 | 0.00812 | 0.31894 | 1.81504 | 1.94392 | 6.726 | 13.776 | 144.162 | 115.324 | 6.318 | 152.251 |

The skills below use 2,000 paired episode bootstrap replicates. Entries are percent skill with the 95% interval in brackets. The `h=1` moving column uses total decoded physical loss. The later moving column uses decoded block-only loss.

| Axis | Verdict | Latent vs persistence | Latent vs climatology | Physical vs persistence | Physical vs climatology | Moving vs persistence |
|---|---|---:|---:|---:|---:|---:|
| One step, teacher forced | **PASS** | +94.5 [91.5, 96.4] | +99.6 [99.4, 99.7] | +47.5 [34.6, 60.2] | +95.9 [94.1, 97.5] | +58.3 [41.3, 72.4] |
| Free `h=2` | Diagnostic | +95.6 [91.9, 97.8] | +98.9 [98.1, 99.5] | +75.0 [66.6, 82.5] | +96.7 [95.5, 97.8] | +74.3 [59.4, 86.6] |
| Free `h=5` | **PASS** | +93.9 [88.2, 97.4] | +95.7 [92.0, 98.1] | +89.5 [79.7, 94.7] | +95.6 [92.0, 97.7] | +76.1 [41.3, 94.3] |
| Free `h=8` | Diagnostic | +90.7 [84.3, 95.1] | +91.5 [86.4, 95.4] | +89.8 [76.0, 96.3] | +93.1 [86.1, 97.3] | +67.3 [10.4, 95.1] |
| Free `h=10` | **PASS** | +88.0 [81.4, 93.0] | +89.0 [83.4, 93.5] | +89.7 [75.0, 96.7] | +89.6 [78.0, 96.3] | +65.1 [−1.1, 96.1] |
| Free `h=15` | Diagnostic meets forecast thresholds | +82.4 [75.0, 88.1] | +83.6 [77.3, 88.7] | +90.4 [77.3, 97.3] | +88.1 [75.0, 96.3] | +62.3 [−13.7, 96.9] |

The moving-only intervals at `h=10` and `h=15` include zero. The registered moving-only criterion requires a positive point estimate. The four aggregate intervals at each horizon clear zero. The registered decision through `h=10` still requires the failed static representation floor. At `h=1`, the decoded forecast beat decoded persistence and climatology while exact-state persistence had lower physical loss (7.107 versus 9.008).

**Latent-norm stability INCONCLUSIVE as a formal gate.** The plan gives no acceptance threshold for norms. Observed versus free-running mean L2 norms at `h=1,2,5,8,10,15` were 14.00/13.97, 13.89/13.87, 13.87/13.81, 13.94/13.85, 13.95/13.93 and 13.64/13.63. The largest mean difference was 0.089 latent L2. At `h=15`, the 5th–95th percentile spans were 10.81–15.20 observed and 11.05–15.35 free running. Over the same horizons, free-running MSE rose from 0.00813 to 0.31894.

## Step 7 — Local next-latent spread

**PASS for a material measured spread above the JPEG floor. INCONCLUSIVE for a stochastic predictor requirement.** Ten neighbors from 4,911 fit windows in 48 episodes were evaluated against each of the 3,375 valid one-step windows in 32 test crops. The reference quantities in latent L2 were 0.186 RMS JPEG shift, 6.075 RMS observed model-step displacement and 1.202 official one-step RMSE.

| Neighbor search | Next-latent RMS spread | JPEG multiple | Motion multiple | Predictor error multiple | Mean distinct fit episodes |
|---|---:|---:|---:|---:|---:|
| Joint Euclidean | 4.836 | 26.0× | 0.796× | 4.02× | 1.48 |
| Mean squared distance per coordinate within each block | 7.010 | 37.7× | 1.154× | 5.83× | 2.30 |
| Joint Euclidean, one neighbor per fitting episode | 11.804 | 63.4× | 1.943× | 9.82× | 10.00 |

On the original 256 forecast anchors, joint spread was 4.191 L2, 22.5× the JPEG shift, 0.784× the observed displacement and 3.36× the predictor error. Across all test windows, the ten nearest joint neighbors were still an RMS L2 distance of 19.83 in the 576-dimensional context and 3.06 in the scaled action block. Overlapping windows produced most of the closest matches. Spreading the bank across episodes increased context distance to 27.37 and increased target spread. Finite matching error and omitted history leave the intrinsic conditional spread unresolved.

## Reproduction

From the repository root, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv_gpu/bin/python -I -B -u src/codex_gate21.py analyze` to rerun against the cache. The `prepare` stage regenerates the manifest and full mirror scaler. The `encode` stage resumes from completed per-episode files. The numerical report, including every per-horizon comparison and climatology endpoint ID, is `results/gate21.json`.

An independent pass rebuilt the split directly from the mirror episode index, recomputed the full-column action moments and checked all cache files. An augmented least-squares solve recovered the ridge weights and the three reported pose RMSEs. The upstream `JEPA.rollout` matched the final sliding implementation exactly over 24 anchors × 15 transitions on CUDA. Using the same cached input on CPU gave a maximum difference of `2.22e-5` across 69,120 values. Three values exceeded the CUDA comparison tolerance. The registered teacher/free `h=1` test was run within the same CUDA backend.
