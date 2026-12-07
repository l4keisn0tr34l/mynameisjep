# STATUS: READY   (reviewed and marked ready by the coordinator 2026-12-07 ~15:50). SEQUENCING (updated): do the venv setup and the --smoke run right after JOB_1's seed 1 finishes (see JOB_1 step 2), report smoke problems immediately in docs/pc_jobs/DONE_2_smoke.md (push to pc-results) and do NOT start the pilot until the coordinator confirms; the pilot runs after JOB_1 is finished.
# JOB 2: random-duration PushT pilot

Do exactly this in `~/jepresearch` on Ubuntu 24.04 under WSL2 after the coordinator marks this job READY and you pull main. Follow [the PC agent protocol](../PC_AGENT.md) and [the preregistration](JOB_2_prereg.md). The target PC has a Ryzen 7 3700X (8 cores, 16 threads), RTX 3060 Ti (8 GB) and at least 50 GB disk available at allocation. Keep the job in the Linux filesystem. Run one GPU job at a time. **UNVERIFIED** on the target host. The coordinator has performed a source review, with no smoke, rollout, benchmark rendering, encoding or probe fitting.

1. Confirm setup and inputs. Run `nvidia-smi` in WSL and verify the idle 3060 Ti and a driver supporting CUDA 12.6 or newer. Check free disk on the Linux filesystem. Maintain at least **10 GiB free** even during setup. Allow about **5 GiB** for the separate venv, additional download/build space and **<0.2 GiB** for pilot outputs, all **UNVERIFIED**. Check the checkpoint directory has `weights.pt` and `config.json` and that `~/ext_repos/LeWorldModel/{jepa,module}.py` already exists as in Job 1. Verify `weights.pt` SHA-256 is `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`. Verify the copied mirror pool contains its manifest and 20 chunks totaling 267,896 frames, and the Gate 21 folder has its manifest, episode NPZs and full-mirror action scaler. Leave the original venv, code checkout and caches in place. If a required cache or source checkout is missing, stop and report the exact missing path. If just the two checkpoint assets are missing, use the optional pinned Hugging Face command in step 2.

2. Set up the isolated venv. These commands are for the PC after READY. Use the pinned stable-worldmodel source archive through pip. CUDA wheels come from PyTorch's wheel index. The runtime never fetches data or weights. Use existing Ubuntu Python 3.12 with venv support. Stop on incompatible driver, missing venv support or package resolution failure after the retry rule below. The version pins and resolved footprint are **UNVERIFIED** on WSL2. [PyTorch CUDA wheel matrix](https://pytorch.org/get-started/previous-versions/) · [Pinned stable-worldmodel dependencies](https://github.com/galilai-group/stable-worldmodel/blob/85d325cc77449c3889e52b03ee7e561cb2fc0383/pyproject.toml)

   ```bash
   cd ~/jepresearch
   set -e
   set -o pipefail
   mkdir -p results/pc/job2
   df -h .
   python3.12 -m venv venv_job2
   mkdir -p venv_job2/tmp
   export TMPDIR="$PWD/venv_job2/tmp"
   export PIP_DISABLE_PIP_VERSION_CHECK=1

   venv_job2/bin/python -m pip install --no-cache-dir --only-binary=:all: \
     --index-url https://download.pytorch.org/whl/cu126 \
     'torch==2.8.0' 'torchvision==0.23.0'

   venv_job2/bin/python -m pip install --no-cache-dir --only-binary=:all: \
     'numpy==2.2.6' 'transformers==4.57.6' 'einops==0.8.2' \
     'gymnasium==1.2.2' 'pygame==2.6.1' 'pymunk==7.2.0' \
     'shapely==2.1.2' 'opencv-python-headless==4.12.0.88'

   venv_job2/bin/python -m pip install --no-cache-dir \
     'stable-worldmodel @ https://codeload.github.com/galilai-group/stable-worldmodel/tar.gz/85d325cc77449c3889e52b03ee7e561cb2fc0383'

   venv_job2/bin/python -m pip check
   venv_job2/bin/python -m pip freeze > results/pc/job2/install_versions.txt
   du -sh venv_job2
   df -h .
   ```

   If an otherwise-ready host needs the checkpoint, use this during setup only. The following writes to the pre-authorized checkpoint cache location from the PC agent setup. Recheck the checksum and free disk before proceeding. [Pinned checkpoint](https://huggingface.co/quentinll/lewm-pusht/tree/22b330c28c27ead4bfd1888615af1340e3fe9052)

   ```bash
   venv_job2/bin/hf download quentinll/lewm-pusht weights.pt config.json \
     --revision 22b330c28c27ead4bfd1888615af1340e3fe9052 \
     --local-dir "$HOME/ext_repos/lewm_pusht_ckpt"
   ```

3. Run smoke first. Use a Bash shell with `set -o pipefail` so the Python status survives `tee`. Runs are offline. Both commands automatically pick up completed compatible chunks. The second smoke invocation deliberately exercises resume and must log validation of the saved chunk and end with `SMOKE_OK`. Require ten episodes and 1,340 observations per arm, the two stochastic episode replays, the five-command paired branch check, the counted duration audit and frozen BatchNorm. The smoke omits D7 probe fitting and the pilot statistical gates.

   ```bash
   cd ~/jepresearch
   set -o pipefail
   export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
   venv_job2/bin/python -I -B -u src/stoch_pusht.py --smoke \
     2>&1 | tee -a results/pc/job2/smoke.log
   # Continue only after the command exits 0 and smoke/gates.json says SMOKE_OK.
   venv_job2/bin/python -I -B -u src/stoch_pusht.py --smoke \
     2>&1 | tee -a results/pc/job2/smoke.log
   ```

4. Run the pilot after both smoke invocations succeed. Collect and encode 100 matched episodes per arm, enumerate the five-command reference branches, and refit the D7 pose probe once on the original mirror. The pilot is a single GPU process. Follow `pilot.log` for episode/chunk and gate progress. Allow a 1–2 hour slot as an **UNVERIFIED** estimate. Record observed time, peak allocated/reserved VRAM from the report, actual venv size, output size and free disk.

   ```bash
   cd ~/jepresearch
   set -o pipefail
   export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
   venv_job2/bin/python -I -B -u src/stoch_pusht.py --pilot \
     2>&1 | tee -a results/pc/job2/pilot.log
   ```

5. Stop on any input, checkpoint, disk, controller, resume-provenance or replay integrity error. Stop on any scientific FAIL or INCONCLUSIVE (exit 2, with `gates.json`). After a transient interruption or OOM, clear only the external contention or wait for resources and rerun the same command once. If the same error repeats, stop and record it verbatim. Preserve completed chunks and report any ambiguity. Use the preregistered thresholds even if a gate narrowly misses. This job ends with the pilot and the decision report. Full collection and training require separate coordinator authorization even if all four gates pass.

6. Write `docs/pc_jobs/DONE_2.md` with exact commands, provenance, gate verdicts, wall time, GPU/disk use, deviations and verbatim errors. Follow [PC agent protocol](../PC_AGENT.md) to commit and push the small reports/logs and `DONE_2.md` to `pc-results`. Stage only the available `smoke.log`, `pilot.log`, `install_versions.txt`, `smoke/gates.json`, `pilot/gates.json` under `results/pc/job2/`, and `DONE_2.md`. Keep the NPZs, manifests and venv on the PC. Follow the Job 1 polling instructions for the next READY job.

## Output and later head training

- `results/pc/job2/{smoke,pilot}/pool/manifest.json` and `pool/chunk_*.npz` contain the stochastic data. The paired control has the same layout under `nominal/`. Each chunk contains 10 complete episodes. Use `z` (FP16, 192), `action_scaled` (FP32, 2), `state` (FP32, 7), `episode` (int32) and `step` (int32), matching the mirror chunk schema. Frame `t` carries the outgoing command at row `t`. The final observation's unused action is the standardized zero-command placeholder. The mirror action scaler is recorded in each manifest. No RGB, JPEGs or video are written.
- `results/pc/job2/{smoke,pilot}/trace/trace_*.npz` stores raw action tapes, realized and requested substeps, counted elapsed time, RGB SHA-256 hashes, float64 physical readbacks, goal state, contact counts and success flags. The manifest records reset seeds and options for replay. `pilot/branches/episode_<id>_step_<t>.npz` stores each reference endpoint's FP16 latent, physical state, contact count and duration tape in lexicographic order. Use its episode and step to recover the anchor latent from `nominal/` and the fixed commands from `trace/`. Both trace types carry privileged evaluation data.
- A future full run targets `results/pc/job2/full/pool/{manifest.json,chunk_*.npz}` and `full/trace/trace_*.npz` with 2,000 independent episodes, 268,000 rows and the 1,900/50/50 split in the preregistration. The current CLI implements smoke and pilot only.
- TODO for that later job in `src/heads.py` only. Give the existing `POOL` constant a CLI or environment override for `Data` to use the stochastic `pool/` in training. Keep the existing five-command indexing and schema. For stochastic evaluation, also route the current Gate 21-only test/pose/climatology readers to the selected pool's `test` split, using training-only climatology inputs and distinct results/checkpoint paths. Restrict predictor inputs to `z` and `action_scaled`. The pool path switch is sufficient for the existing training loader. Evaluation currently has additional fixed mirror paths.
