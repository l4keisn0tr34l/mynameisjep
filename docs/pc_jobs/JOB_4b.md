# STATUS: READY   (coordinator, 2026-12-07 ~19:45; DONE_4a verified APIs and found the pre-registration compatible).
# COORDINATOR RULES FOR THIS JOB (override anything below that conflicts):
# 1. Run `git pull origin main` first; run the --smoke mode of src/diamond_probe.py FIRST and push its log; if smoke passes its own integrity gates, CONTINUE to the full pre-registered run without waiting for approval; if it fails, you may fix IMPLEMENTATION bugs in src/diamond_probe.py only (log every change with a short diff in results/pc/job4b/CHANGES.md); never change docs/pc_jobs/JOB_4b_prereg.md criteria, thresholds or decision rules.
# 2. Run prereg sections A-E (evaluator validation, G2-style spread, paired attribution with the accumulation null, ALE branch/sticky checks). DEFER section F (true-vs-learned perturbation gain): the RAM addresses are UNVERIFIED; do not edit RAM on test anchors.
# 3. Breakout first, then Pong, then Boxing; one GPU job at a time; keep real free disk > 15 GB; commit results/pc/job4b/ (JSON, logs, small files) to pc-results after each game and write docs/pc_jobs/DONE_4b.md at the end (what was run, wall time, deviations, verbatim errors) plus a short results table WITHOUT interpretation beyond the registered decision rules.
# 4. If you find a defect in the prereg itself (unmeasurable gate, ambiguity), STOP that sub-analysis, write it to DONE_4b.md, and continue with the others; the coordinator decides amendments.

# JOB 4b — Headless pretrained DIAMOND inference

**Start only after the coordinator marks this job READY.** [JOB 4a](JOB_4a.md) and its `DONE_4a.md` findings are prerequisites. This draft was written from source at DIAMOND `5bcd1599755b4f2fae8e5e079e02f0728e174965`. DONE_4a was unavailable during drafting. The coordinator must reconcile the PC's findings against the checks below before releasing the job. Numeric criteria and decisions are frozen in the [preregistration](JOB_4b_prereg.md).

## Verify against DONE_4a

- Record the external source commit and license, active venv and Python/Torch/CUDA/Gymnasium/ALE versions, ROM hashes and permitted provenance, official checkpoint and config hashes, plus default throughput and VRAM. Reuse the venv and files provisioned for JOB 4a. DIAMOND's source pins Gymnasium 0.29.1 and ale-py 0.9.0. If the PC uses a different source revision or package version, cite the exact differences and have the coordinator reconcile the run before READY.
- Confirm ACTION meanings and ordering, fixed outer repeat four, inner repeat one, p=0, no-op reset, 64×64 RGB and training life-loss/LSTM semantics. Confirm `Agent.load` reads the official checkpoint and that the downloaded `config/agent/default.yaml` and `config/env/atari.yaml` jointly instantiate with the real action count. Confirm the stock sampler takes B×4×3×64×64 and B×4 long actions and returns B×3×64×64. `DiffusionSampler.sample` starts with standard normal and quantizes the denoiser's clean output. Its zero-churn shipped default is Euler K=3. Sampler config is read from the checkout's trainer YAML because pretrained play overrides the agent and env config only.
- Verify that in-process `AtariPreprocessing` matches the official vector train path over nonterminal frames. The synchronous collection adapter applies the official life-loss masking to the replay and actor state while preserving emulator continuity. Score uses the stock sampler with separately keyed RNG and bypasses `WorldModelEnv` reward, end and auto-reset logic. Check whether the PC's `ALEState`, `getRAM`, `getScreenRGB` and `setRAM` APIs match the pinned source. Log actual clone/restore and sticky-latch results as specified.
- Do not substitute downloads, IDs, checkpoint formats, heuristic tracking rules or emulator defaults silently. If ROM access needs acceptance, reuse the JOB 4a stop procedure. Stop the affected game on unresolved wrapper/branch divergence or failed tracker validation. A shortfall or unavailable arm remains in the report with its status.

## Run after READY

Run from this research repository with the external DIAMOND venv selected. Set these paths to the JOB 4a checkout, local Hugging Face `atari_100k` directory containing `config/` and `models/`, and the probe artifact root. A single process owns each game/output directory. Each invocation auto-creates game subdirectories and resumes complete immutable shards. The score manifest fixes the member chunk and tracker files. Use a fresh output root if changing probe code, environment, inputs or chunk size.

```bash
diamond_checkout="$HOME/ext_repos/diamond_job/diamond"
diamond_assets="/absolute/path/to/atari_100k"
diamond_probe_output="$PWD/results/pc/job4b"

python src/diamond_probe.py --stage collect --game Breakout --diamond "$diamond_checkout" \
  --assets "$diamond_assets" --output "${diamond_probe_output}_smoke" --smoke
python src/diamond_probe.py --stage score --game Breakout --diamond "$diamond_checkout" \
  --assets "$diamond_assets" --output "${diamond_probe_output}_smoke" --smoke --member-chunk 4
```

Smoke uses two calibration and two test windows, can run without a palette, and produces no registered verdict. It checks wrapper and factual-replay parity, model repeatability, action/context alignment and truth identity. Measure peak allocated/reserved VRAM and elapsed NFE with chunk 4, and separately repeat the score smoke with chunk 1 using its own root and the same collection seed. Capture stdout, timing JSON and the runtime versions. Pick a chunk size before full scoring based on memory and speed. Extrapolate the registered NFE count after timing, and report it before proceeding if the hardware limit is exceeded. Prefer serial games and preserve the split within each game.

For each game in order Breakout, Pong, Boxing run the following, substituting the appropriate audited files.

```bash
game=Breakout
diamond_palette="/absolute/path/to/Breakout-palette.json"
diamond_labels="/absolute/path/to/Breakout-calibration-labels.json"

python src/diamond_probe.py --stage collect --game "$game" --diamond "$diamond_checkout" \
  --assets "$diamond_assets" --output "$diamond_probe_output"
python src/diamond_probe.py --stage sticky --game "$game" --diamond "$diamond_checkout" \
  --assets "$diamond_assets" --output "$diamond_probe_output"
python src/diamond_probe.py --stage score --game "$game" --diamond "$diamond_checkout" \
  --assets "$diamond_assets" --output "$diamond_probe_output" --member-chunk 4 \
  --palette "$diamond_palette" --labels "$diamond_labels"
```

Each calibration NPZ retains the real RGB window. `obs[3+h]` is truth at lead h. Use accepted episodes 1–16 for tuning detector rules, and 17–32 for manual labels and verification. A palette JSON maps object names to rule objects with `crop: [x0,y0,x1,y1]` (exclusive upper bounds in 64×64), `colors: [[r,g,b],…]`, RGB Euclidean `tolerance`, and inclusive pixel `area: [min,max]`. Names are `ball,paddle` for Breakout, `ball,left_paddle,right_paddle` for Pong and `white_player,black_player` for Boxing. Label JSON is a list of rows containing zero-padded shard `attempt` (e.g. `"0017"`), `lead` (0,4,8,16,32), and each named object's manually annotated centroid `[x,y]` or `null` for true absence. Retain the frozen rules, all 80 validation labels per game, and the validation summary.

The optional `--stage perturb` uses the same palette and labels and adds `--ram-edits /absolute/path/to/game-ram-edits.json`. Enable it only after verifying addresses and signed edits from ROM-matched evidence and calibration. The ledger supplies `rom_sha256`, `mapping_source`, `calibration_record` (stable references), and an `episodes` list with `attempt` and `cells`. Each attempt needs all 12 `{kind, amplitude, writes, contact_free_context}` cells or a `{kind, amplitude, reason}` for a predeclared qualification failure. A write is `[index, expected_old_byte, new_byte]` in the pinned ALE API. Preserve the resolved ROM mapping, verified byte semantics and calibration evidence. The code reconstructs the boundary before the four-frame context from the logged prefix, checks reference and sham, refreshes and checks raw frames, and rebuilds both model inputs from ALE. The address/encoding audit and contact annotations remain PC inputs.

After scoring the three games, run the registered decision.

```bash
python src/diamond_probe.py --stage decision --output "$diamond_probe_output"
```

## Return to the coordinator

Report source/asset hashes and compatibility findings, reset and replay identity, sticky trace counts, tracker label coverage, rejected attempts, distinct test contexts, action/shuffle coverage and NFE/wall times/peak VRAM. Return per-game `summary.json`, `tracker_validation.json`, `sticky.json`, run manifests, timing and failure logs, and the aggregate `decision.json`. If RAM verification closes, include the edit ledger and `perturb_summary.json`. Keep replay and score shards off the results branch and retain compact summaries per the repo handoff rules. Report validation sweep, per-member and ensemble-mean curves and intervals, the convergence check, each observed/null/excess recovery at the registered lead, and every unavailable arm. Do not commit or claim a run from this DRAFT.

## Coordinator addendum (2026-12-07 ~20:05), after reading the PC agent's progress report
- Smoke, collection cost estimate and the freeze-palette-then-label procedure are all as required: proceed. Keep the discipline you described (tune only on shards 1-16, label shards 17-32 from raw images, never re-tune after seeing validation). If the Breakout tracker FAILS the prereg validation (precision/recall >= 90%, median error <= 1.5 px, p90 <= 3 px), report it as failed and stop Breakout scoring as the prereg says; do not loosen thresholds. If you think the failure comes from label noise (your labels are visual estimates, about +-1 px) or from a known ambiguity (ball touching the paddle, ball inside bricks), record that in DONE_4b.md with the evidence, but do not change criteria; the coordinator decides any amendment.
- Order: Breakout complete -> push -> Pong -> push -> Boxing. Boxing's torso-centre tracker is the hardest: budget at most ~2 hours of palette/label work; if it cannot be validated, skip Boxing's object-level scores (pixel and feature metrics still run) and say so.
- Do not spend effort on section F or on any extra analysis. Keep pushing to pc-results after each game. Real free disk > 15 GB.
