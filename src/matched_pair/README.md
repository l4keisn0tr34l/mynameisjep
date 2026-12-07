# Offline matched-pair Atari trainer

The trainer consumes pre-collected Breakout episodes and fits a pixel EDM model or a latent EDM model from scratch. Both use the four-frame action/time-conditioned U-Net implementation from the local [DIAMOND checkout](https://github.com/eloialonso/diamond). The training and validation contract is in the [matched-pair spec](../../docs/codex/matched_pair_spec.md).

## CPU smoke and analytic estimate

Run from the repository root in a Python 3.11+ environment with NumPy and PyTorch. Validation and the coordinate readout also need OpenCV. Point `--diamond` at a separate source checkout if it differs from `~/ext_repos/foundations/diamond`. The implementation was checked against commit `5bcd1599755b4f2fae8e5e079e02f0728e174965`. DIAMOND weights, ALE and the online DIAMOND training dependencies are unnecessary here.

```sh
CUDA_VISIBLE_DEVICES='' venv/bin/python -B -m src.matched_pair.train --smoke
CUDA_VISIBLE_DEVICES='' venv/bin/python -B -m src.matched_pair.estimate
```

Smoke runs 20 updates in each architecture on random 64×64 RGB and actions, with temporary checkpoints and a resume at update 10. It checks latent stop-gradient boundaries, both switching outcomes, common replay order and a K=3 sample. Widths, batch sizes and warmup are reduced for smoke. The estimator builds production models for exact parameter counts and walks meta-tensor shapes for operation and activation proxies. Its bandwidth and TFLOP/s inputs are assumptions, and its output excludes measured hardware performance.

## Frozen corpus contract

Use a versioned JSON manifest with the following structure. Populate all six lists, with a unique directory per episode and distinct episode IDs and full-game reset seeds across the splits of each law. Across laws, episode IDs and seed IDs may correspond. The manifest is read-only. Store each episode in a directory relative to the manifest and put SHA-256 values in `episode.sha256` keyed by array name without `.npy`.

```text
format: 1
game: "Breakout"
root_seed: 32050
actions: ["NOOP", "FIRE", "RIGHT", "LEFT"]
partitions:
  fixed:  {train: [episode, ...], validation: [episode, ...], test: [episode, ...]}
  random: {train: [episode, ...], validation: [episode, ...], test: [episode, ...]}
episode:  {id: "unique-string", seed: 1234, path: "fixed/train/episode-0001",
           decisions: N, sha256: {rgb: "...", actions: "...", reward: "...",
                                  terminated: "...", truncated: "...", life_loss: "..."}}
```

| File | Array |
| --- | --- |
| `rgb.npy` | uint8 `[N+1,64,64,3]`, including the final actual frame. |
| `actions.npy` | Integer `[N]` loaded in minimal-action order. Action `i` takes frame `i` to frame `i+1`. |
| `reward.npy` | Finite raw rewards `[N]`. The auxiliary uses the sign. |
| `terminated.npy`, `truncated.npy`, `life_loss.npy` | Boolean `[N]`. A file contains one full game through termination or truncation and retains life boundaries and frame continuity. |

The corpus producer retains the spec's provenance, clipped rewards, intended and realized repeats, native tick indices, wrapper RNG/branch state and replay and duplicate audit alongside these arrays. The trainer reads only the fields in the table and checks the selected split's file hashes. It memory-maps RGB8 and materializes only sampled frames. The sampled paired windows contain six frames and five actions. Each start is uniformly eligible within the training split, with replacement and no window touching a life-loss, truncation or termination transition. Auxiliary sequences stay inside a life segment, can end on its real final transition, and mask suffix padding, truncation and the four burn-in steps. The end label is life loss or environment termination. Hidden repeats never enter either model.

## Train and select after coordinator release

Run one fresh output directory per architecture, law, seed and precision. The same law and seed give both architectures identical ordered window IDs and auxiliary sequence IDs, irrespective of microbatch size. The last line exposes the ordered dynamics-window digest. Each arm uses separate stateless streams for batch sampling, log σ, spatial noise, offset noise and switching. Checkpoints retain both optimizers, counters, input signatures and the digest needed to continue the same order. Use `--resume` with the same command and inputs. `--until` gives an absolute stopping update for a resumable partial run. Default checkpoints are retained every 50k, and `latest.pt` is written atomically every 1k and at the requested endpoint.

```sh
python -m src.matched_pair.train --architecture pixel --law fixed --seed 0 \
  --device cuda:0 --config src/matched_pair/config.json \
  --manifest /path/to/corpus/manifest.json --output /path/to/separate/runs/pixel-fixed-0
```

Run both architectures on both laws with the same config. Seed 0 is the pilot and seeds 1 and 2 are replications. The schedule is 400k dynamics updates and 100k auxiliary updates. The effective dynamics batch has 16 ordered pairs and 32 supervised transitions. Use the same precision in every compared cell. If BF16 is unsupported, set `"precision": "fp32"` in a separate config and use distinct run directories.

For each latent candidate, fit the frozen train-only RGB and object-coordinate readouts using `python -m src.matched_pair.evaluate readout --manifest MANIFEST --law LAW --palette PALETTE --device cuda:0 --checkpoint SNAPSHOT --output READOUT_DIR`. Readout checkpoints can also resume. Select candidates with `python -m src.matched_pair.evaluate select --manifest MANIFEST --law LAW --palette PALETTE --device cuda:0 --anchors ANCHORS --candidates CANDIDATES --output SELECTION_JSON`.

- `ANCHORS` is JSON with `corpus_sha256`, `law` and an ordered `anchors` list of 128 objects with `episode_id` and zero-based observation index `start`. Each refers to an independent full game in the validation split. Freeze one list per law for both architectures and all candidates.
- `CANDIDATES` is a JSON list of the eight scheduled checkpoints. Each item has a `checkpoint` path and, for latent candidates, a `readout` path to the complete `readout.pt`. Relative paths resolve against the candidate list. The selection JSON records all scores and selects the smallest sum of physical mean-member error at leads 8 and 16, breaking ties toward the earliest update. It also records the latent readout floor and the coordinate oracle audit. `physical_growth_over_floor` is the signed difference between forecast and readout-floor physical mean squared error on the same anchors and leads. The floor uses the frozen RGB readout on encoded true frames, then the same ball/paddle tracker as the forecast.

Primary selection uses K=3 Euler, ρ=7, endpoints [.002,5], zero churn and standard-Gaussian initialization for each transition. The sampling API also supports churn=1 with all sigmas active, unit added noise and the corrected first denoise at σ̂. Reserve churn for the spec's separately logged random-law diagnostic.

Run the descriptive sampler check on a latent snapshot and its fitted readout after selection.

```sh
python -m src.matched_pair.evaluate sampler-check --manifest MANIFEST --law LAW \
  --palette PALETTE --checkpoint SNAPSHOT --readout READOUT_PT --anchors ANCHORS \
  --output SAMPLER_JSON
```

The check uses the first 32 validation anchors, four paired draws, and the lead-8 transition on both true and K=3-generated histories. For each history and logged command sequence, K=3 and K=20 start from the same Gaussian draw with zero churn. The JSON gives tracked object-coordinate, normalized RGB and latent RMS discrepancies, plus visibility by object.

## PC warmup before any GPU rental

After coordinator release, run the fixed-law pixel and latent cells **serially**, using the same replay order, seed 0, effective 16 paired windows per dynamics batch, 32 auxiliary sequences per batch, microbatch two paired windows and two sequences, and a common precision policy. Use the training command above with `--profile` and a fresh directory per cell. It runs 50 warmup updates and 200 timed optimizer updates, with the regular every-fourth auxiliary, plus stop-gradient assertions and switching counters. Keep the profile stdout logs and the `latest.pt` from each cell.

Measure and retain:

1. Synchronized plain-update wall time, wall time including auxiliary updates, and incremental auxiliary time. Record elapsed data stall, effective transitions/s and the ordered window digest.
2. Peak allocated and reserved GPU bytes, fit/OOM with the microbatch sizes and precision, and FP32 parameter/optimizer policy. If either cell OOMs, retry once at microbatch one, keeping effective batches and the shared switching coin. Report the retry's sizes with its own measurements.
3. First, middle and last measured losses, plus auxiliary reward/end losses, encoder gradient norms from dynamics and auxiliary before clipping, verified latent stop-gradient transitions and the realized switching count.
4. Synchronized fixed-action K=3 rollout time and image-equivalent NFE in both architectures. Time one frozen latent readout minibatch after a warmup minibatch. Run `python -m src.matched_pair.evaluate profile --manifest MANIFEST --law fixed --palette PALETTE --device cuda:0 --checkpoint PROFILE_DIR/latest.pt` for each profile checkpoint. Record the batch size and observed loss.
5. The per-cell time and fit envelope using 400,000 × plain-update seconds + 100,000 × incremental auxiliary seconds, then add separately projected validation and readout time. Report risks and fit before any rental decision.

## Implementation choices and limits

- The pixel model uses the native DIAMOND U-Net, zero output **weights**, quantized clean outputs and the shipped EDM coefficients. Its paired training loss is teacher-forced at both leads, as specified for this comparison. The online DIAMOND trainer feeds its preceding denoised estimate into later losses. The local auxiliary adapter reuses DIAMOND blocks and reproduces the shipped residual and LSTM shapes and initialization for pixel. Latent retains the reward head's bottleneck attention with downsampling removed. The separate latent dynamics U-Net has no attention or spatial downsampling. Its output convolution starts with both weights and bias at zero.
- The latent encoder has four deterministic residual stages and emits 16×8×8. The encoder and reconstructed clean estimate use `3*tanh(z/3)`. The raw residual MSE is computed before the clean clamp. Both future targets and noisy inputs are detached. The batch-wide coin replaces only the newest history item in the second transition. Replacement uses one denoise of a corrupted first target, with the output detached, and carries no state across updates. The other coin outcome encodes the real first target again with gradients. This implements the local specification's choices where JEDI's paper leaves details open.
- BF16 autocast is used for eligible ops. The reward LSTM, residual coefficients, scalar losses, reductions, parameters and Adam state run in FP32. Validation and readout fitting use FP32. The coordinate audit uses frozen tracker annotations on train RGB, with a visible-only normalized coordinate MSE and visibility BCE. This is an evaluation audit with tracker-derived labels. Implementation measurements apply to this precision and batching policy.
- The offline experiment uses a frozen actor-collected corpus, equal update opportunities, real-only auxiliary training and train-only readouts. Online replay policy updates, imagined actors/critics, EMA selection, JEDI's exact emulator wrapper and author training assets are outside this implementation. Corpus generation, held-out competence and true-law branch tests remain in the evaluation protocol and require collected data, fixtures and a validated tracker. The checkpoint selector consumes only the declared validation fixtures.
- The production data, GPU fit, GPU throughput, full validation and trained-model competence remain unmeasured in this CPU-only brief. Random-tensor smoke establishes wiring and resume behavior.
