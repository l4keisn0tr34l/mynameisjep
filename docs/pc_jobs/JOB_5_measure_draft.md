# JOB 5 measurement draft

**DRAFT. Hold until `docs/pc_jobs/DONE_4b.md` exists and the coordinator releases this job.** The release can follow an inconclusive JOB 4b. Use one PC GPU job, run the two arms serially on one device, and cap total wall time at **45 minutes**, including fallback attempts and the short evaluator profile. Write measurements to `results/pc/job5/`. [JOB 4b interpretation](JOB_4b_INTERPRETATION_NOTE.md) · [Matched-pair specification](../codex/matched_pair_spec.md)

## Inputs

- Use the same versioned, read-only fixed-law Breakout replay, manifest and seed 0 for both arms. Use the matched-pair corpus protocol and record the manifest SHA-256, the selected split and eligible window counts. Have the corpus prepared before the timed job. The random-policy CPU smoke replay is unsuitable for this profile.
- Record the repository and DIAMOND revisions, Python/Torch/CUDA versions, GPU model, driver, available VRAM at launch and config hash. Use BF16 autocast with FP32 parameters, reductions and optimizer state. If BF16 is unsupported, use one separately named FP32 config and run both arms with it.
- Use `src/matched_pair/config.json` with **16 paired windows = 32 scored dynamics transitions** per update, plus **32 auxiliary sequences of length 19** every fourth update. Use **two paired windows** and **two auxiliary sequences** per microbatch.

## Execution

1. Start one 45-minute watchdog for the full job. Budget up to 20 minutes per arm including any OOM retry, leaving up to five minutes for the short evaluator profiles and final reporting. Stop on the deadline. Keep the completed measurements and mark any timed block that did not finish.
2. Profile pixel, then latent. Start each in a fresh scratch checkpoint directory. Save stdout, stderr and the exit status per attempt under `results/pc/job5/`. The trainer uses 50 warmup updates and 200 timed updates, resetting CUDA peak counters at the start of the timed block.

   ```sh
   python -m src.matched_pair.train --architecture "$arm" --law fixed --seed 0 \
     --device cuda:0 --config "$config" --manifest "$manifest" \
     --output "$scratch/$arm" --profile
   ```

3. On CUDA OOM, retain the exact error and retry that arm once in a fresh process and output directory, setting both microbatch sizes to **one** while retaining the effective batches and common replay order. Record the fallback config and timings separately. A second OOM ends that arm.
4. Within the remaining budget, use the same manifest and validated Breakout palette to profile the K=3 fixed-action rollout for each completed arm and the latent train-only readout minibatch. Use each arm's actual profile checkpoint, including the fallback checkpoint if applicable. Capture JSON and errors under `results/pc/job5/`.

   ```sh
   python -m src.matched_pair.evaluate profile --law fixed --device cuda:0 \
     --manifest "$manifest" --palette "$palette" --checkpoint "$profile_dir/latest.pt"
   ```

## Report

- Record actual warmup and timed update counts, fit status at the planned sizes, peak allocated and reserved VRAM in bytes and GiB, actual microbatch sizes, precision and restart count. Include incomplete attempts and elapsed wall time.
- Report synchronized plain and auxiliary-inclusive update times, incremental auxiliary time and mean data stall. Convert the emitted plain and mixed transitions per second to optimizer updates per second by dividing by 32. Report both rates and verify equal ordered dynamics-window digests for completed arms.
- Retain first, middle and final timed losses, auxiliary reward/end losses, latent dynamics and auxiliary encoder gradient norms, the stop-gradient assertion count and the realized switch count.
- Report rollout wall time, members, leads and NFE for each arm. Record the latent readout batch size, seconds and loss. Project train-only GPU hours per cell as `(400000 × plain update seconds + 100000 × incremental auxiliary seconds) / 3600`. Budget validation and readout separately from that projection.
- Save a compact summary and raw logs in `results/pc/job5/`. Keep checkpoints in scratch. This job measures cost and fit before any rental decision.
