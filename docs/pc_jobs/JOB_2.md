# STATUS: READY for setup and smoke. Pilot approval is a separate coordinator decision.

# JOB 2 | Random-duration PushT pilot

Use Bash in `~/jepresearch` on Ubuntu 24.04 under WSL2. Follow the [PC agent protocol](../PC_AGENT.md) and [preregistration](JOB_2_prereg.md). Start setup and smoke after Job 1 seed 1 finishes. Run one GPU job at a time, using the Linux filesystem and the WSL2 RTX 3060 Ti. All Job 2 setup, runtime measurements and outcomes are **UNVERIFIED**.

## 1. Check the PC and inputs

Confirm with `nvidia-smi` that the GPU is idle and the driver supports CUDA 12.6 or newer. Check the two checkpoint files in `~/ext_repos/lewm_pusht_ckpt/`, `~/ext_repos/LeWorldModel/{jepa,module}.py`, the Gate 21 manifest, scaler and episode NPZs, and the mirror pool manifest and 20 chunks covering 267,896 frames. The script checks the frozen reference hashes before collection. A rebuilt cache must match those bytes. Stop and report the exact missing or changed input. Verify `weights.pt` SHA-256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`.

## 2. Set up the isolated venv

The preflight reserves 10 GiB of free disk plus 5 GiB for installed packages, 12 GiB of temporary download and unpack space, and 1 GiB of output headroom. These deliberately conservative setup budgets and the resolved WSL footprint are **UNVERIFIED**. Every package phase checks its remaining budget, on the same filesystem used for pip's temporary files. An insufficient-space check stops before the relevant phase, including the venv creation. Pip reports capture resolved package URLs and wheel/source hashes for installation. Preserve them across retries. [PyTorch CUDA wheel matrix](https://pytorch.org/get-started/previous-versions/) · [Pinned SWM base dependencies](https://github.com/galilai-group/stable-worldmodel/blob/85d325cc77449c3889e52b03ee7e561cb2fc0383/pyproject.toml)

```bash
cd ~/jepresearch
set -euo pipefail
mkdir -p results/pc/job2
job2_gib=$((1024 * 1024 * 1024))
job2_setup="$PWD/results/pc/job2"
job2_attempt=$(date -u +%Y%m%dT%H%M%S%N)
job2_python="$PWD/venv_job2/bin/python"

job2_free() {
  df -B1 --output=avail "$PWD" | tail -1
}

job2_disk_guard() {
  local phase=$1 need_gib=$2 free
  free=$(job2_free)
  printf '%s %s free_bytes=%s required_GiB=%s\n' \
    "$(date -u +%FT%TZ)" "$phase" "$free" "$need_gib" | tee -a "$job2_setup/setup_disk.log"
  if (( free < need_gib * job2_gib )); then
    printf 'Disk preflight blocked %s before any writes by that phase\n' "$phase" >&2
    return 1
  fi
}

job2_phase() {
  local phase=$1 need=$2 status=0
  shift 2
  job2_disk_guard "$phase-before" "$need"
  /usr/bin/time -v -o "$job2_setup/setup-$job2_attempt-$phase.time" "$@" || status=$?
  printf '%s exit=%s free_bytes=%s\n' "$phase" "$status" "$(job2_free)" | tee -a "$job2_setup/setup_disk.log"
  if (( status != 0 )); then
    return "$status"
  fi
  job2_disk_guard "$phase-after" 11
}

job2_disk_guard pre-venv 28
if [[ ! -x "$job2_python" ]]; then
  job2_phase venv 28 python3.12 -m venv venv_job2
fi
mkdir -p venv_job2/tmp
export TMPDIR="$PWD/venv_job2/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1
[[ "$(stat -c %d "$PWD")" == "$(stat -c %d "$TMPDIR")" ]]
job2_phase cuda 28 "$job2_python" -m pip install --no-cache-dir --only-binary=:all: \
  --report "$job2_setup/setup-$job2_attempt-cuda.json" \
  --index-url https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126'
job2_phase wheels 16 "$job2_python" -m pip install --no-cache-dir --only-binary=:all: \
  --report "$job2_setup/setup-$job2_attempt-wheels.json" \
  'numpy==2.2.6' 'transformers==4.57.6' 'einops==0.8.2' \
  'gymnasium==1.2.2' 'pygame==2.6.1' 'pymunk==7.2.0' 'shapely==2.1.2' \
  'opencv-python-headless==4.12.0.88' 'Pillow==13.0.0'
job2_phase swm 17 "$job2_python" -m pip install --no-cache-dir \
  --report "$job2_setup/setup-$job2_attempt-swm.json" \
  'stable-worldmodel @ https://codeload.github.com/galilai-group/stable-worldmodel/tar.gz/85d325cc77449c3889e52b03ee7e561cb2fc0383'
job2_phase verify 11 "$job2_python" -m pip check
"$job2_python" -c 'from importlib.metadata import version; from PIL import features; import torch; assert version("torch") == "2.8.0+cu126" and version("torchvision") == "0.23.0+cu126" and torch.version.cuda == "12.6"; assert features.version_feature("libjpeg_turbo") == "3.2.0"; print(torch.__version__, torch.version.cuda, features.version_feature("libjpeg_turbo"))' \
  | tee "$job2_setup/setup_builds.txt"
sha256sum venv_job2/lib/python3.12/site-packages/pillow.libs/libjpeg* | tee -a "$job2_setup/setup_builds.txt"
job2_jpeg_sha=$(cut -d ' ' -f1 < <(sha256sum venv_job2/lib/python3.12/site-packages/pillow.libs/libjpeg*))
[[ "$job2_jpeg_sha" == cc04bc42fd6296e81d24d13955fb95bd829624f6c74105eaf4a7fcf2ce42e048 ]]
"$job2_python" -m pip freeze > "$job2_setup/install_versions.txt"
du -sh venv_job2
job2_disk_guard setup-complete 11
```

If only the two checkpoint files are missing, this setup-only download is allowed. Budget on the checkpoint filesystem too, and verify the `weights.pt` checksum above after downloading. [Pinned checkpoint](https://huggingface.co/quentinll/lewm-pusht/tree/22b330c28c27ead4bfd1888615af1340e3fe9052)

```bash
df -h "$HOME/ext_repos"
job2_disk_guard checkpoint-before 11
venv_job2/bin/hf download quentinll/lewm-pusht weights.pt config.json \
  --revision 22b330c28c27ead4bfd1888615af1340e3fe9052 \
  --local-dir "$HOME/ext_repos/lewm_pusht_ckpt"
job2_disk_guard checkpoint-after 11
```

## 3. Run both smoke invocations and report to the coordinator

Run both pipelines from Bash. Each invocation must exit zero. The second must validate one saved chunk, independently replay persisted data, and produce `smoke/resume_receipt.json`. A new smoke attempt invalidates the previous receipt. Both passes must use the pilot's paired raw and JPEG q95 encoding. Smoke covers ten episodes and 1,340 observations per arm, two replayed episodes, ordered contact diagnostics and a known push, repeat-batch controls, counted duration and frozen BatchNorm. The pilot fits D7.

```bash
cd ~/jepresearch
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

job2_smoke() {
  local label=$1
  shift
  local -a job2_codes
  if venv_job2/bin/python -I -B -u src/stoch_pusht.py --smoke --jpeg-q95 "$@" \
       2>&1 | tee -a "results/pc/job2/smoke-$label.log"; then
    job2_codes=("${PIPESTATUS[@]}")
  else
    job2_codes=("${PIPESTATUS[@]}")
  fi
  printf '%s python=%s tee=%s\n' "$label" "${job2_codes[0]}" "${job2_codes[1]}" \
    | tee -a results/pc/job2/smoke_exit_codes.log
  (( job2_codes[0] == 0 && job2_codes[1] == 0 )) || return 1
  venv_job2/bin/python -I -B -c 'import json; from pathlib import Path; assert json.loads(Path("results/pc/job2/smoke/gates.json").read_text())["verdict"] == "SMOKE_OK"'
}

job2_smoke first
job2_smoke resume --resume
test -s results/pc/job2/smoke/resume_receipt.json
sha256sum results/pc/job2/smoke/resume_receipt.json
```

Immediately after a failure or a successful second pass, write `docs/pc_jobs/DONE_2_smoke.md` and push it to `pc-results` under the PC protocol. Include the two smoke logs that exist, `smoke_exit_codes.log`, `smoke/gates.json`, `smoke/first_gates.json`, `smoke/first_pass.json`, `smoke/resume_receipt.json`, any `smoke/failed_attempt_*.json`, and setup disk, version, build and install reports. Put the receipt SHA-256 and setup/runtime observations in the report. Keep pools, traces and branch data on the PC.

## 4. Run the pilot only after all three conditions are met

1. Job 1 has finished.
2. Both smoke commands exited zero, the second validated resume, and the successful smoke report is newer than the last edit to `src/stoch_pusht.py`.
3. The coordinator has supplied a fresh `docs/pc_jobs/JOB_2_PILOT_APPROVED` in this checkout. The coordinator writes JSON with `"job1_complete": true`, `"smoke_receipt_sha256"` set to the posted receipt SHA-256, and `"option_a": false` for the ordinary pilot or `true` to authorize `--option-a`. Pull that confirmation after reporting smoke. The script checks the file, its freshness, the receipt and both smoke manifests under one shared lock.

Both raw and q95 latents are evaluated with the same frozen D7 fit when the pilot reaches G-render. Keep the original raw cache as the scientific input. The paired q95 diagnostic is enabled by default and can be skipped only in an exploratory smoke with `--no-jpeg-q95`, which writes to `smoke_raw_only/`. A valid two-pass pilot smoke uses `--jpeg-q95` as shown above. For the goal-marker check, add `--mirror-lance /path/to/train.lance` when a local read-only copy extracted from the pinned Gate 21 mirror archive is available. Verify that archive's SHA-256 against the Gate 21 manifest before supplying it. Review the sampled footprint comparison before claiming visual parity. Without the pixels, the report marks the comparison **UNVERIFIED**. The regular pilot runtime and resource peak are **UNVERIFIED**.

```bash
cd ~/jepresearch
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
test -s docs/pc_jobs/JOB_2_PILOT_APPROVED
venv_job2/bin/python -I -B -u src/stoch_pusht.py --pilot --jpeg-q95 \
  2>&1 | tee -a results/pc/job2/pilot.log
```

## 5. Retry and reporting

Stop on an integrity error, scientific FAIL, or INCONCLUSIVE. A scientific STOP exits 2 and lists upstream results and any skipped gates. Integrity errors include the affected object or replay location in the failed-attempt report. For ordinary interruption, OOM, disk or dependency failure, record the exact error, stage and diagnosis. Clear the resource or resolution blocker, then retry the failing stage once. During setup keep the earlier successful pip reports and redeclare the variables and helpers from step 2 in a fresh Bash session and rerun just the failing `job2_phase` invocation with a new `job2_attempt` value. Never retry a provenance/integrity mismatch as if it were an interruption. Preserve the affected evidence and report the exact object. A coordinator-authorized invalidation must move the named chunk or branch receipt and its data together out of the stage directory before regenerating that artifact. A retry of a failed second smoke still checks the preserved first result and committed chunk. Preserve the earlier logs. If the diagnosed error repeats, stop and report it.

Write `docs/pc_jobs/DONE_2.md` with exact commands, provenance, gate results, wall time, resource peaks, deviations and verbatim errors. Push the small reports and logs to `pc-results` under the PC protocol, including the smoke report, pilot log, `{smoke,pilot}/gates.json`, `{smoke,pilot}/stages.json`, any failed-attempt reports and the setup reports. Stage resource metrics apply to one invocation. Setup time files record each package phase's peak RSS. Disk readings bracket phases and are not measurements of their transient minima. Keep venv, caches, chunk and branch manifests and NPZ payloads on the PC. Full collection and head training require separate coordinator authorization after any pilot pass.

## Outputs and later head training

- `results/pc/job2/{smoke,pilot}/{pool,nominal}/` stores latent chunks and explicit arm/law manifests. Each chunk has 10 episodes. Fields are `z` (FP16, 192), `action_scaled` (FP32, 2), `state` (FP32, 7), `episode` and `step` (int32). Row `t` carries the outgoing command. The final observation uses a standardized zero placeholder. Derive proprio from state indices `[0,1,5,6]`.
- `trace/trace_*.npz` stores episode IDs, reset seeds, tape, counts, time, raw RGB SHA-256, float64 physics, visible fractions, separation, overlay `goal_pose` and scored `goal_state`. In a q95-enabled run it also stores paired q95 latents and raw/q95 shifts. Each `trace/commit_*.json` binds one trace and both pool chunks by content hash. RGB frames and JPEGs stay in memory.
- `pilot/branches/episode_<id>_step_<t>.npz` contains identity, raw and q95 endpoint latents, physical endpoints, geometry and privileged contacts and durations. Its JSON receipt binds the arrays, raw input trace, manifests, encoder and measured controls. Read the raw anchor and locked actions from the nominal pool and trace.
- A future full run targets 2,000 independent episodes, 268,000 rows and the 1,900/50/50 split. The current CLI offers smoke and pilot. A separately authorized head-training change will route the current mirror-only readers and scaler-aware training loader to the new pool. Use only `z` and `action_scaled` as predictor inputs.
