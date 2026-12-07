"""Job 2 offline PushT collector and preregistered pilot gates (UNVERIFIED on PC)."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import logging
import os
from pathlib import Path
import random
import shutil
import time

# Set these before importing Torch, Hugging Face or SDL.
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
    SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pc/job2"
EXT = Path.home() / "ext_repos"
MIRROR_SLICE = EXT / "lewm_cache/gate21"
SWM_REV = "85d325cc77449c3889e52b03ee7e561cb2fc0383"
SWM_ARCHIVE = f"https://codeload.github.com/galilai-group/stable-worldmodel/tar.gz/{SWM_REV}"
DURATIONS = np.array([5, 10, 15], dtype=np.uint8)
FRAMES, WIDTH, STRIDE, CHUNK, BATCH = 134, 192, 5, 10, 32
COMMANDS = FRAMES - 1
MASTER_SEED = 27027
MIN_FREE = 10 * 1024**3
PHYS_ATOL, LATENT_ATOL = 1e-8, 1e-5
FLOORS = np.array([5.3, 2.7, 3.9])
ARMS = ("nominal", "stoch")
PHYSICAL_FIELDS = (
    "agent_x", "agent_y", "block_x", "block_y", "block_angle_wrapped",
    "agent_vx", "agent_vy", "block_vx", "block_vy", "block_angle",
    "block_angular_velocity", "agent_angle", "agent_angular_velocity",
)
COUNT_FIELDS = ("actual_substeps", "all_contact_points", "block_contact_points", "success")
POOL_SCHEMA = {
    "z": ((FRAMES, WIDTH), "float16"), "action_scaled": ((FRAMES, 2), "float32"),
    "state": ((FRAMES, 7), "float32"), "episode": ((FRAMES,), "int32"),
    "step": ((FRAMES,), "int32"),
}
TRACE_SCHEMA = {
    "actions": ((COMMANDS, 2), "float32"),
    **{
        f"{arm}_{key}": (shape, dtype)
        for arm in ARMS
        for key, (shape, dtype) in {
            "requested": ((COMMANDS,), "uint8"),
            "counts": ((COMMANDS, len(COUNT_FIELDS)), "int32"),
            "elapsed": ((COMMANDS,), "float64"),
            "physical": ((FRAMES, len(PHYSICAL_FIELDS)), "float64"),
            "rgb_sha256": ((FRAMES,), "S64"),
            "goal_state": ((7,), "float64"),
        }.items()
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_local(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rng(episode_id, stream):
    return np.random.Generator(np.random.PCG64([MASTER_SEED, episode_id, stream]))


def reset_seed(episode_id):
    return int(rng(episode_id, 0).integers(0, 2**32, dtype=np.uint32))


def sample_durations(episode_id):
    return rng(episode_id, 2).choice(DURATIONS, COMMANDS)


def make_cohort(smoke):
    first, sizes = (0, (5, 0, 5)) if smoke else (100, (50, 10, 40))
    episodes = []
    for split, size in zip(("train", "val", "test"), sizes):
        for _ in range(size):
            index = len(episodes)
            episode_id = first + index
            episodes.append({
                "id": episode_id, "row": FRAMES * index, "length": FRAMES,
                "split": split, "reset_seed": reset_seed(episode_id),
                "policy": "broad" if episode_id % 5 == 0 else "contact_biased",
            })
    require(len({e["reset_seed"] for e in episodes}) == len(episodes), "Duplicate reset seed")
    return episodes


def disk_guard(path, reserve=0):
    free = shutil.disk_usage(path).free
    require(free - reserve >= MIN_FREE, f"10 GiB disk floor at {path}. Free {free}, reserve {reserve}")
    return free


def atomic_write(path, write):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    folder = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def write_json(path, data):
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(payload))


def write_npz(path, arrays):
    atomic_write(path, lambda stream: np.savez(stream, **arrays))


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def validate_arrays(path, arrays, schema, episodes, *, flatten):
    require(arrays.keys() == schema.keys(), f"Unexpected NPZ fields in {path}")
    for key, (trailing, dtype) in schema.items():
        shape = (len(episodes) * trailing[0], *trailing[1:]) if flatten else (len(episodes), *trailing)
        values = arrays[key]
        require(values.shape == shape and values.dtype == np.dtype(dtype), f"Bad {path}:{key} schema")
        if values.dtype.kind == "f":
            require(np.isfinite(values).all(), f"Nonfinite {path}:{key}")


def versions():
    names = (
        "stable-worldmodel", "torch", "torchvision", "transformers", "einops",
        "numpy", "gymnasium", "pygame", "pymunk", "shapely", "opencv-python-headless",
    )
    swm = importlib.metadata.distribution("stable-worldmodel")
    source = json.loads(swm.read_text("direct_url.json") or "{}")
    require(source.get("url") == SWM_ARCHIVE, "Install stable-worldmodel from the pinned Job 2 archive")
    return {name: importlib.metadata.version(name) for name in names}


class Encoder:
    def __init__(self):
        self.model, self.metadata = load_local("codex_gate20").load_model()
        self.model.to("cuda")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        self.buffers = [
            (tensor, tensor.clone())
            for module in self.model.modules() if isinstance(module, torch.nn.BatchNorm1d)
            for tensor in (module.running_mean, module.running_var, module.num_batches_tracked)
        ]

    @torch.inference_mode()
    def __call__(self, rgb):
        require(rgb.dtype == np.uint8 and rgb.shape[1:] == (224, 224, 3), "Expected native 224px RGB")
        encoded = np.empty((len(rgb), WIDTH), dtype=np.float32)
        for start in range(0, len(rgb), BATCH):
            frames = rgb[start:start + BATCH]
            tensor = torch.from_numpy(frames).to("cuda").permute(0, 3, 1, 2)
            tensor = (tensor / 255 - self.mean) / self.std
            latent = self.model.encode({"pixels": tensor[:, None]})["emb"][:, 0]
            require(latent.shape == (len(frames), WIDTH), "Bad LeWM latent shape")
            encoded[start:start + len(frames)] = latent.cpu().numpy()
        require(np.isfinite(encoded).all(), "Nonfinite FP32 latent")
        return encoded

    def check_frozen(self):
        require(not any(m.training for m in self.model.modules()), "LeWM left eval mode")
        require(not any(p.requires_grad for p in self.model.parameters()), "LeWM graph is trainable")
        require(bool(self.buffers) and all(torch.equal(a, b) for a, b in self.buffers), "BatchNorm drift")


def make_env():
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401 (registers the pinned Gymnasium environment)

    return gym.make(
        "swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array",
        render_action=False, with_target=True, disable_env_checker=True,
    ).unwrapped


def physical(env):
    return np.array([
        *env._get_obs(), *env.block.velocity, env.block.angle, env.block.angular_velocity,
        env.agent.angle, env.agent.angular_velocity,
    ], dtype=np.float64)


def frame_hash(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest().encode("ascii")


class Simulator:
    def __init__(self):
        self.env = make_env()
        require(self.env.dt == 0.01 and self.env.control_hz == 10 and self.env.action_scale == 100
                and (self.env.k_p, self.env.k_v) == (100, 20), "Unexpected PushT controller constants")
        self.block_points = 0
        self.native_contact = self.env._handle_collision
        self.env._handle_collision = self.contact

    def contact(self, arbiter, space, data):
        self.native_contact(arbiter, space, data)
        a, b = (shape.body for shape in arbiter.shapes)
        if ((a is self.env.agent and b is self.env.block)
                or (b is self.env.agent and a is self.env.block)):
            self.block_points += len(arbiter.contact_point_set.points)

    def reset(self, seed):
        self.block_points = 0
        self.env.reset(seed=seed)

    def step(self, action, duration):
        env, calls, elapsed = self.env, 0, 0.0
        space = env.space
        native_step = space.step

        def counted_step(dt):
            nonlocal calls, elapsed
            native_step(dt)
            calls += 1
            elapsed += dt

        self.block_points = 0
        space.step = counted_step
        if duration != 10:
            # Upstream uses int(1 / (dt * control_hz)). Land inside the integer bin.
            # dt, gains, relative-target computation and native integrator stay fixed.
            env.control_hz = 1 / (env.dt * (int(duration) + 0.5))
        try:
            _, _, success, truncated, _ = env.step(action)
        finally:
            env.control_hz = 10
            del space.step
        require(not truncated and calls == duration and abs(elapsed - 0.01 * calls) <= 1e-12,
                f"Duration audit failed. Scheduled {duration}, counted {calls}, elapsed {elapsed}")
        counts = (calls, env.n_contact_points, self.block_points, int(success))
        return counts, elapsed


def policy_actions(sim, ep):
    policy = rng(ep["id"], 1)
    for _ in range(COMMANDS):
        agent = np.asarray(sim.env.agent.position)
        target = agent + 100.0 * policy.uniform(-1, 1, size=2)
        if ep["policy"] == "contact_biased":
            block = np.asarray(sim.env.block.position)
            target = np.clip(target, block - 30, block + 30)
        target = np.clip(target, 65, 447)
        yield np.clip((target - agent) / 100, -1, 1).astype(np.float32)


def rollout(sim, seed, actions, duration, *, render=True):
    sim.reset(seed)
    rgb = np.empty((FRAMES, 224, 224, 3), dtype=np.uint8) if render else None
    result = {
        "actions": np.empty((COMMANDS, 2), dtype=np.float32),
        "requested": duration,
        "counts": np.empty((COMMANDS, len(COUNT_FIELDS)), dtype=np.int32),
        "elapsed": np.empty(COMMANDS, dtype=np.float64),
        "physical": np.empty((FRAMES, len(PHYSICAL_FIELDS)), dtype=np.float64),
        "rgb_sha256": np.zeros(FRAMES, dtype="S64"),
        "goal_state": np.asarray(sim.env.goal_state).copy(),
    }

    def observe(row):
        result["physical"][row] = physical(sim.env)
        if rgb is not None:
            image = sim.env.render()
            require(image.shape == (224, 224, 3) and image.dtype == np.uint8, "Bad PushT RGB render")
            rgb[row] = image
            result["rgb_sha256"][row] = frame_hash(image)

    observe(0)
    for t, (action, steps) in enumerate(zip(actions, duration, strict=True)):
        result["actions"][t] = action
        result["counts"][t], result["elapsed"][t] = sim.step(action, steps)
        observe(t + 1)
    return result, rgb


def geometric_free(a, b):
    free = np.ones(a.shape[:-1], dtype=bool)
    for state in (a, b):
        agent, block = state[..., :2], state[..., 2:4]
        free &= np.linalg.norm(agent - block, axis=-1) > 100
        free &= np.minimum(agent, 512 - agent).min(axis=-1) > 25
    return free


def pool_rows(ep, record, encoded, scaler):
    # Each row carries the outgoing command. The last observation has no command.
    actions = np.vstack((record["actions"], np.zeros((1, 2), dtype=np.float32)))
    mean, scale = scaler
    return {
        "z": encoded.astype(np.float16),
        "action_scaled": ((actions - mean) / scale).astype(np.float32),
        "state": record["physical"][:, :7].astype(np.float32),
        "episode": np.full(FRAMES, ep["id"], dtype=np.int32),
        "step": np.arange(FRAMES, dtype=np.int32),
    }


def chunk_paths(out, index):
    name = f"chunk_{index:03d}.npz"
    return out / "trace" / f"trace_{index:03d}.npz", out / "nominal" / name, out / "pool" / name


def checked_chunk(paths, arrays, batch, scaler):
    trace = arrays[0]
    validate_arrays(paths[0], trace, TRACE_SCHEMA, batch, flatten=False)
    for arm, path, pool in zip(ARMS, paths[1:], arrays[1:], strict=True):
        validate_arrays(path, pool, POOL_SCHEMA, batch, flatten=True)
        require(np.array_equal(pool["episode"], np.repeat([e["id"] for e in batch], FRAMES))
                and np.array_equal(pool["step"], np.tile(np.arange(FRAMES), len(batch))),
                f"Misaligned rows in {path}")
        requested, actual = trace[f"{arm}_requested"], trace[f"{arm}_counts"][..., 0]
        expected = (np.full_like(requested, 10) if arm == "nominal"
                    else np.stack([sample_durations(e["id"]) for e in batch]))
        require(np.array_equal(expected, requested) and np.array_equal(requested, actual)
                and np.max(np.abs(trace[f"{arm}_elapsed"] - 0.01 * actual)) <= 1e-12,
                f"Invalid duration trace in {path}")
        require(np.array_equal(pool["state"], trace[f"{arm}_physical"][..., :7]
                               .reshape(-1, 7).astype(np.float32)), f"Misaligned state in {path}")
        raw = np.pad(trace["actions"], ((0, 0), (0, 1), (0, 0))).reshape(-1, 2)
        require(np.array_equal(pool["action_scaled"], ((raw - scaler[0]) / scaler[1]).astype(np.float32)),
                f"Misaligned outgoing actions in {path}")


def collect(sim, encode, out, episodes, scaler):
    traces = {}
    for offset in range(0, len(episodes), CHUNK):
        batch = episodes[offset:offset + CHUNK]
        paths = chunk_paths(out, offset // CHUNK)
        disk_guard(out, 20 * 1024**2)
        if all(path.is_file() for path in paths):
            arrays = [read_npz(path) for path in paths]
            checked_chunk(paths, arrays, batch, scaler)
            logging.info("Validated saved chunk %03d through episode %d", offset // CHUNK, batch[-1]["id"])
        else:
            require(not paths[-1].exists(), f"Committed chunk has missing companions: {paths[-1]}")
            metadata, nominal_rows, stochastic_rows = [], [], []
            for ep in batch:
                seed = ep["reset_seed"]
                nominal, rgb = rollout(sim, seed, policy_actions(sim, ep), np.full(COMMANDS, 10, np.uint8))
                nominal_rows.append(pool_rows(ep, nominal, encode(rgb), scaler))
                del rgb
                actions = nominal.pop("actions")
                stochastic, rgb = rollout(sim, seed, actions, sample_durations(ep["id"]))
                stochastic_rows.append(pool_rows(ep, stochastic, encode(rgb), scaler))
                del rgb
                stochastic.pop("actions")
                require(nominal["rgb_sha256"][0] == stochastic["rgb_sha256"][0]
                        and np.array_equal(nominal["goal_state"], stochastic["goal_state"])
                        and np.allclose(nominal["physical"][0], stochastic["physical"][0], rtol=0, atol=PHYS_ATOL),
                        f"Matched reset mismatch in episode {ep['id']}")
                metadata.append({
                    "actions": actions,
                    **{f"nominal_{k}": v for k, v in nominal.items()},
                    **{f"stoch_{k}": v for k, v in stochastic.items()},
                })
                logging.info("Collected and encoded episode %d (%s)", ep["id"], ep["policy"])
            arrays = [
                {key: np.stack([item[key] for item in metadata]) for key in TRACE_SCHEMA},
                *[{key: np.concatenate([item[key] for item in rows]) for key in POOL_SCHEMA}
                  for rows in (nominal_rows, stochastic_rows)],
            ]
            checked_chunk(paths, arrays, batch, scaler)
            encode.check_frozen()
            disk_guard(out, 20 * 1024**2)
            for path, data in zip(paths, arrays, strict=True):
                write_npz(path, data)
            logging.info("Committed chunk %03d", offset // CHUNK)
        trace = arrays[0]
        for i, ep in enumerate(batch):
            traces[ep["id"]] = {key: value[i] for key, value in trace.items()}
    return traces


def seed_replays(sim, encode, out, episodes, traces, smoke):
    intervals = []
    official = make_env()
    try:
        limit = 2 if smoke else 4
        _, _, path = chunk_paths(out, 0)
        persisted = read_npz(path)["z"].reshape(-1, FRAMES, WIDTH)
        for i, ep in enumerate(episodes[:limit]):
            episode_id, seed = ep["id"], ep["reset_seed"]
            trace = traces[episode_id]
            require(reset_seed(episode_id) == seed, f"Reset seed drift for {episode_id}")
            nominal, _ = rollout(sim, seed, policy_actions(sim, ep), np.full(COMMANDS, 10, np.uint8),
                                 render=False)
            requested = sample_durations(episode_id)
            require(np.array_equal(nominal["actions"], trace["actions"])
                    and np.array_equal(requested, trace["stoch_requested"]), f"Tape drift for {episode_id}")
            replay, rgb = rollout(sim, seed, trace["actions"], requested)
            err = float(np.max(np.abs(replay["physical"] - trace["stoch_physical"])))
            require(err <= PHYS_ATOL and np.array_equal(replay["counts"], trace["stoch_counts"])
                    and np.array_equal(replay["rgb_sha256"], trace["stoch_rgb_sha256"])
                    and np.array_equal(replay["goal_state"], trace["stoch_goal_state"]),
                    f"G-seed stochastic trace mismatch for {episode_id}")
            require(np.array_equal(encode(rgb).astype(np.float16), persisted[i]),
                    f"G-seed cached FP16 mismatch for {episode_id}")
            official.reset(seed=seed)
            for t in range(16):
                require(frame_hash(official.render()) == trace["nominal_rgb_sha256"][t]
                        and np.allclose(physical(official), trace["nominal_physical"][t],
                                        rtol=0, atol=PHYS_ATOL), f"Stock nominal parity mismatch for {episode_id}:{t}")
                if t < 15:
                    official.step(trace["actions"][t])
            intervals.append({"episode": episode_id, "max_physical_abs_error": err, "frames_replayed": FRAMES})
    finally:
        official.close()
    return intervals


def run_block(sim, ep, trace, t, tape):
    sim.reset(ep["reset_seed"])
    for action, steps in zip(trace["actions"][:t], trace["nominal_requested"][:t], strict=True):
        sim.step(action, steps)
    anchor = sim.env.render()
    require(frame_hash(anchor) == trace["nominal_rgb_sha256"][t]
            and np.allclose(physical(sim.env), trace["nominal_physical"][t], rtol=0, atol=PHYS_ATOL),
            f"G-seed anchor restore mismatch for {ep['id']}:{t}")
    states, counts = [], []
    for action, steps in zip(trace["actions"][t:t + STRIDE], tape, strict=True):
        count, _ = sim.step(action, steps)
        counts.append(count)
        states.append(physical(sim.env))
    return sim.env.render(), np.stack(states), np.array(counts)


def angle_wrap(radians):
    return (radians + np.pi) % (2 * np.pi) - np.pi


def repeated_block(sim, encode, ep, trace, t):
    tape = (10,) * STRIDE
    first, state, counts = run_block(sim, ep, trace, t, tape)
    second, replay_state, replay_counts = run_block(sim, ep, trace, t, tape)
    end = t + STRIDE
    require(frame_hash(first) == trace["nominal_rgb_sha256"][end]
            and np.allclose(state, trace["nominal_physical"][t + 1:end + 1], rtol=0, atol=PHYS_ATOL)
            and np.array_equal(counts, trace["nominal_counts"][t:end]),
            f"G-seed restored nominal endpoint disagrees with collection for {ep['id']}:{t}")
    physical_err = float(np.max(np.abs(state - replay_state)))
    require(np.array_equal(first, second) and np.array_equal(counts, replay_counts)
            and physical_err <= PHYS_ATOL, f"G-seed branch replay mismatch for {ep['id']}:{t}")
    a, b, same = (encode(frame[None])[0] for frame in (first, second, first))
    require(np.max(np.abs(a - b)) <= LATENT_ATOL and np.max(np.abs(a - same)) <= LATENT_ATOL,
            f"G-seed FP32 branch mismatch for {ep['id']}:{t}")
    return {
        "repeated_physical_max_abs": physical_err,
        "repeated_latent_max_abs": float(np.max(np.abs(a - b))),
        "repeated_render_l2": float(np.linalg.norm(a - b)),
        "reencoded_rgb_l2": float(np.linalg.norm(a - same)),
    }


def extremes_differ(rgb_a, rgb_b, state_a, state_b):
    delta = (state_a - state_b)[:5]
    delta[4] = angle_wrap(delta[4])
    return rgb_a != rgb_b and bool(np.max(np.abs(delta)) > 1e-3)


def select_anchors(episodes, traces):
    starts = np.arange(10, FRAMES - STRIDE)
    candidates = {"free": [], "contact": []}
    coverage = {
        f"{arm}_{policy}": {"windows": 0, "free": 0, "contact_near": 0, "confirmed_contact": 0}
        for arm in ARMS for policy in ("broad", "contact_biased")
    }
    for ep in episodes:
        if ep["split"] != "test":
            continue
        trace = traces[ep["id"]]
        for arm in ARMS:
            states = trace[f"{arm}_physical"]
            counts = trace[f"{arm}_counts"][:, 2]
            contact = np.lib.stride_tricks.sliding_window_view(counts, STRIDE)[starts].any(axis=1)
            free = geometric_free(states[starts], states[starts + STRIDE]) & ~contact
            row = coverage[f"{arm}_{ep['policy']}"]
            for k, value in (("windows", len(starts)), ("free", free.sum()),
                             ("contact_near", (~free).sum()), ("confirmed_contact", contact.sum())):
                row[k] += int(value)
            if arm == "nominal":
                for key, mask in (("contact", contact), ("free", free)):
                    if mask.any():
                        candidates[key].append((ep, int(starts[mask][0])))
    contact = candidates["contact"][:8]
    used = {ep["id"] for ep, _ in contact}
    free = [(ep, t) for ep, t in candidates["free"] if ep["id"] not in used][:8]
    return {"free": free, "contact": contact}, coverage


def rms_spread(values):
    displacement = values - values.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))


def branches(sim, encode, directory, ep, trace, t):
    tapes = np.array(list(itertools.product(DURATIONS, repeat=STRIDE)), dtype=np.uint8)
    states = np.empty((len(tapes), len(PHYSICAL_FIELDS)))
    contacts = np.empty(len(tapes), dtype=np.int32)
    latents = np.empty((len(tapes), WIDTH), dtype=np.float32)
    rgb = np.empty((BATCH, 224, 224, 3), dtype=np.uint8)
    extreme_hashes = []
    repeat = repeated_block(sim, encode, ep, trace, t)
    for first in range(0, len(tapes), BATCH):
        group = tapes[first:first + BATCH]
        for i, tape in enumerate(group):
            k = first + i
            frame, physics, counts = run_block(sim, ep, trace, t, tape)
            rgb[i], states[k], contacts[k] = frame, physics[-1], counts[:, 2].sum()
            if k in (0, len(tapes) - 1):
                extreme_hashes.append(frame_hash(frame))
        latents[first:first + len(group)] = encode(rgb[:len(group)])
    stored = latents.astype(np.float16)
    durable = stored.astype(np.float64)
    require(np.isfinite(durable).all(), f"Nonfinite branch FP16 for {ep['id']}:{t}")
    rounding = float(np.sqrt(np.mean(np.sum((durable - latents)**2, axis=1))))
    floor = max(0.001, rounding, repeat["repeated_render_l2"], repeat["reencoded_rgb_l2"])
    # Subtracting the shared anchor before centering leaves this spread unchanged.
    spread = rms_spread(durable)
    angles = states[:, 4]
    center = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    angle = float(np.degrees(np.sqrt(np.mean(angle_wrap(angles - center)**2))))
    metrics = {
        **repeat, "episode": ep["id"], "step": t, "tapes": len(tapes), "rounding_rms_l2": rounding,
        "floor_l2": floor, "spread_l2": spread, "spread_over_floor": spread / floor,
        "extreme_latent_l2": float(np.linalg.norm(durable[0] - durable[-1])),
        "extreme_rgb_and_pose_differ": extremes_differ(*extreme_hashes, states[0], states[-1]),
        "agent_xy_spread": rms_spread(states[:, :2]), "block_xy_spread": rms_spread(states[:, 2:4]),
        "block_angle_spread_deg": angle, "contact_fraction": float(np.mean(contacts > 0)),
    }
    disk_guard(directory, 1024**2)
    write_npz(directory / f"episode_{ep['id']}_step_{t}.npz", {
        "duration": tapes, "z": stored, "physical": states, "block_contact_points": contacts,
    })
    logging.info("Branches %d:%d spread %.4f, floor %.4f", ep["id"], t, spread, floor)
    return metrics


def branch_gates(sim, encode, out, episodes, traces, seed_result, smoke):
    if smoke:
        ep, t = episodes[0], 10
        trace = traces[ep["id"]]
        repeat = repeated_block(sim, encode, ep, trace, t)
        image_a, state_a, _ = run_block(sim, ep, trace, t, (5,) * STRIDE)
        image_b, state_b, _ = run_block(sim, ep, trace, t, (15,) * STRIDE)
        require(extremes_differ(frame_hash(image_a), frame_hash(image_b), state_a[-1], state_b[-1]),
                "G-seed smoke did not separate the all-5 and all-15 tapes")
        return {"G-seed": {"status": "PASS", "replays": seed_result, "branch_control": repeat}}

    anchors, coverage = select_anchors(episodes, traces)
    data = {kind: [branches(sim, encode, out / "branches", ep, traces[ep["id"]], t)
                   for ep, t in selected]
            for kind, selected in anchors.items()}
    full_support = all(len(group) == 8 for group in data.values())
    different = {key: sum(row["extreme_rgb_and_pose_differ"] for row in group)
                 for key, group in data.items()}
    require(all(different[key] > 0 for key, group in data.items() if len(group) == 8),
            "G-seed extreme tapes did not separate in a complete stratum")

    def latent_signal(row):
        return row["spread_l2"] >= 0.05 and row["spread_over_floor"] >= 2

    signal = {key: sum(latent_signal(row) and row["agent_xy_spread"] >= 2 for row in group)
              for key, group in data.items()}
    block_signal = sum(latent_signal(row) and (row["block_xy_spread"] >= 2
                       or row["block_angle_spread_deg"] >= 3) for row in data["contact"])
    passed = all(n >= 4 for n in signal.values()) and block_signal >= 4
    return {
        "G-seed": {"status": "PASS" if full_support else "INCONCLUSIVE",
                   "replays": seed_result, "different_extreme_pairs": different},
        "G-stoch": {"status": ("PASS" if passed else "FAIL") if full_support else "INCONCLUSIVE",
                    "coverage": coverage, "anchors": data, "agent_signal": signal,
                    "block_signal_contact_anchors": block_signal},
    }


def free_flight_candidates(states, actions):
    from pymunk import Vec2d

    candidates = np.empty((len(DURATIONS), len(states), 2), dtype=np.float64)
    for i, (state, action) in enumerate(zip(states, actions, strict=True)):
        xy = Vec2d(*map(float, state[:2]))
        velocity = Vec2d(*map(float, state[5:7]))
        target = xy + action * 100
        for step in range(1, 16):
            acceleration = (target - xy) * 100 + (Vec2d(0, 0) - velocity) * 20
            updated = velocity + acceleration * 0.01
            # Match the native body getter/setter precision with the same vector primitives.
            velocity = Vec2d(float(updated.x), float(updated.y))
            xy += velocity * 0.01
            if step % 5 == 0:
                candidates[step // 5 - 1, i] = xy
    return candidates


def law_gate(traces, smoke):
    counted = np.stack([tr["stoch_counts"][:, 0] for tr in traces.values()])
    if smoke:
        return {"status": "INTEGRITY_PASS", "commands": int(counted.size),
                "counts": [int(np.sum(counted == value)) for value in DURATIONS]}

    code = np.searchsorted(DURATIONS, counted)
    pooled = np.bincount(code.ravel(), minlength=3) / code.size
    position_codes = [code[:, i::STRIDE] for i in range(STRIDE)]
    position = np.stack([np.bincount(col.ravel(), minlength=3) / col.size for col in position_codes])
    adjacent = (3 * code[:, :-1] + code[:, 1:]).ravel()
    pair = (np.bincount(adjacent, minlength=9) / adjacent.size).reshape(3, 3)
    block = code[:, :COMMANDS // STRIDE * STRIDE].reshape(len(code), -1, STRIDE).sum(axis=-1).ravel()
    block_pmf = np.bincount(block, minlength=11) / block.size
    exact = np.ones(1)
    for _ in range(STRIDE):
        exact = np.convolve(exact, np.full(3, 1 / 3))
    hist_ok = (np.max(np.abs(pooled - 1 / 3)) <= 0.015
               and np.max(np.abs(position - 1 / 3)) <= 0.04
               and np.max(np.abs(pair - 1 / 9)) <= 0.02
               and np.max(np.abs(block_pmf - exact)) <= 0.03)

    before = np.concatenate([tr["stoch_physical"][:-1] for tr in traces.values()])
    after = np.concatenate([tr["stoch_physical"][1:] for tr in traces.values()])
    controls = np.concatenate([tr["actions"] for tr in traces.values()])
    free = geometric_free(before, after) & np.concatenate(
        [tr["stoch_counts"][:, 1] == 0 for tr in traces.values()]
    )
    candidates = free_flight_candidates(before[free], controls[free])
    separated = np.logical_and.reduce([
        np.linalg.norm(a - b, axis=1) >= 0.05 for a, b in itertools.combinations(candidates, 2)
    ])
    distance = np.linalg.norm(candidates[:, separated] - after[free, :2][separated], axis=2)
    support = int(separated.sum())
    accuracy = float(np.mean(distance.argmin(axis=0) == code.ravel()[free][separated])) if support else None
    max_residual = float(distance.min(axis=0).max()) if support else None
    status = "FAIL"
    if hist_ok:
        if support < 200:
            status = "INCONCLUSIVE"
        elif accuracy >= 0.995 and max_residual <= 1e-5:
            status = "PASS"
    return {
        "status": status, "commands": int(code.size), "pooled": pooled.tolist(),
        "position": position.tolist(), "position_denominators": [int(col.size) for col in position_codes],
        "pair": pair.tolist(), "pair_count": int(adjacent.size), "block": block_pmf.tolist(),
        "exact_block": exact.tolist(), "block_count": int(block.size), "histogram_checks_pass": bool(hist_ok),
        "inversion_eligible": support, "inversion_accuracy": accuracy, "max_inversion_residual_px": max_residual,
    }


def render_gate(out, episodes):
    d7 = load_local("diag_lewm_tests")
    xtr, ytr, train_ids = d7.pool_arrays("train")
    xv, yv, val_ids = d7.pool_arrays("val")
    pool_files = sorted(d7.POOL.glob("chunk_*.npz"))
    require(len(pool_files) == 20 and len(xtr) + len(xv) == 267896 and len(np.unique(train_ids)) == 1900
            and len(np.unique(val_ids)) == 100, "D7 requires the complete 2,000-episode mirror pool")
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6

    def features(x):
        return torch.as_tensor((x.astype(np.float32, copy=False) - mu) / sd, device="cuda")

    def targets(s):
        return torch.as_tensor(np.concatenate(
            [s[:, :4] / 100.0, np.sin(s[:, 4:5]), np.cos(s[:, 4:5])], axis=1
        ).astype(np.float32), device="cuda")

    torch.manual_seed(27007)
    net = torch.nn.Sequential(
        torch.nn.Linear(WIDTH, 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
        torch.nn.GELU(), torch.nn.Linear(256, 6),
    ).to("cuda")
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    x, y, xval, yval = features(xtr), targets(ytr), features(xv), targets(yv)
    del xtr, ytr, xv, yv
    best, best_state, best_epoch = float("inf"), None, None
    for epoch in range(1, 61):
        for ids in torch.randperm(len(x), device="cuda").split(512):
            loss = (net(x[ids]) - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = (net(xval) - yval).square().mean().item()
        if val < best:
            best, best_state, best_epoch = val, {k: t.clone() for k, t in net.state_dict().items()}, epoch
        if epoch % 10 == 0:
            logging.info("D7 mirror probe epoch %d/60, val MSE %.6g", epoch, val)
    require(best_state is not None, "D7 did not obtain a finite validation score")
    net.load_state_dict(best_state)
    net.eval()

    def errors(z, state):
        with torch.inference_mode():
            pred = net(features(z)).cpu().numpy()
        delta = pred[:, :4] * 100 - state[:, :4]
        angle = np.degrees(angle_wrap(np.arctan2(pred[:, 4], pred[:, 5]) - state[:, 4]))
        squared = np.column_stack((
            np.mean(delta[:, :2].astype(np.float64)**2, axis=1),
            np.mean(delta[:, 2:].astype(np.float64)**2, axis=1),
            angle.astype(np.float64)**2,
        ))
        return squared.sum(axis=0), len(squared)

    mirror = []
    mirror_manifest = json.loads((MIRROR_SLICE / "manifest.json").read_text())
    pool_ids = set(train_ids.tolist()) | set(val_ids.tolist())
    for ep in mirror_manifest["episodes"]:
        if ep["split"] == "test":
            require(ep["id"] not in pool_ids, "D7 mirror test overlaps the probe fit pool")
            with np.load(MIRROR_SLICE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as data:
                start, stop = ep["crop"]
                mirror.append(errors(data["z"][start:stop], data["state"][start:stop]))
    require(len(mirror) == 32, "D7 requires all 32 Gate 21 test episodes")
    test_ids = {ep["id"] for ep in episodes if ep["split"] == "test"}
    new = {}
    for arm in ("nominal", "pool"):
        cohort = []
        for path in sorted((out / arm).glob("chunk_*.npz")):
            data = read_npz(path)
            for start in range(0, len(data["episode"]), FRAMES):
                if int(data["episode"][start]) in test_ids:
                    rows = slice(start, start + FRAMES)
                    cohort.append(errors(data["z"][rows], data["state"][rows]))
        require(len(cohort) == len(test_ids), f"Incomplete {arm} probe test cohort")
        new[arm] = cohort

    boot = np.random.Generator(np.random.PCG64(27008))

    def scores(cohort, bootstrap=False):
        sums, counts = map(np.asarray, zip(*cohort))
        point = np.sqrt(sums.sum(axis=0) / counts.sum())
        require(np.isfinite(point).all(), "Nonfinite pose errors")
        if bootstrap:
            indices = boot.integers(0, len(cohort), (2000, len(cohort)))
            return point, np.sqrt(sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None])
        return point

    mirror_rmse, mirror_boot = scores(mirror, True)
    nominal_rmse, nominal_boot = scores(new["nominal"], True)
    require((mirror_boot > 0).all(), "Undefined D7 bootstrap ratio")
    upper = np.percentile(nominal_boot / mirror_boot, 95, axis=0)
    caps = 1.25 * FLOORS
    if np.any(mirror_rmse > caps):
        status = "INCONCLUSIVE"
    elif np.any(nominal_rmse > caps):
        status = "FAIL"
    else:
        status = "PASS" if np.all(upper <= 1.25) else "INCONCLUSIVE"
    return {
        "status": status, "coordinates": ["agent_xy_px", "block_xy_px", "angle_deg"],
        "mirror": mirror_rmse.tolist(), "nominal": nominal_rmse.tolist(),
        "stochastic_descriptive": scores(new["pool"]).tolist(), "caps": caps.tolist(),
        "ratio": (nominal_rmse / mirror_rmse).tolist(), "upper95_ratio": upper.tolist(),
        "mirror_episodes": len(mirror), "new_episodes": len(test_ids),
        "mirror_frames": sum(row[1] for row in mirror), "new_frames": len(test_ids) * FRAMES,
        "best_epoch": best_epoch, "best_validation_mse": best,
    }


def collection_summary(episodes, traces):
    summary = {}
    for arm, policy in itertools.product(ARMS, ("broad", "contact_biased")):
        subset = [traces[e["id"]] for e in episodes if e["policy"] == policy]
        states = np.stack([tr[f"{arm}_physical"] for tr in subset])
        counts = np.stack([tr[f"{arm}_counts"] for tr in subset])
        summary[f"{arm}_{policy}"] = {
            "episodes": len(subset), "commands_with_block_contact": int(np.sum(counts[..., 2] > 0)),
            "episodes_reaching_goal": int(np.sum(counts[..., 3].any(axis=1))),
            "agent_center_out_of_view_rate": float(np.mean(
                ((states[..., :2] < 0) | (states[..., :2] >= 512)).any(axis=-1)
            )),
            "block_origin_out_of_view_rate": float(np.mean(
                ((states[..., 2:4] < 0) | (states[..., 2:4] >= 512)).any(axis=-1)
            )),
        }
    return summary


def prepare_manifest(out, episodes, encode, package_versions, scaler, smoke):
    mirror_scaler = MIRROR_SLICE / "action_scaler.json"
    manifest = {
        "episodes": episodes, "seed": MASTER_SEED, "stride": STRIDE,
        "chunk_episodes": CHUNK, "encode_batch": BATCH, "duration_support": DURATIONS.tolist(),
        "duration_pmf": [1 / 3] * 3, "substep_seconds": 0.01, "reset_options": {},
        "physical_fields": PHYSICAL_FIELDS, "count_fields": COUNT_FIELDS,
        "stable_worldmodel_commit": SWM_REV, "packages": package_versions,
        "renderer": {"id": "swm/PushT-v1", "resolution": 224, "render_mode": "rgb_array",
                     "relative": True, "render_action": False, "with_target": True},
        "encoder": encode.metadata, "device": torch.cuda.get_device_name(0),
        "action_scaler": {"sha256": digest(mirror_scaler), "mean": scaler[0].tolist(), "scale": scaler[1].tolist()},
        "source_sha256": {
            str(path): digest(path) for path in (
                Path(__file__).resolve(), ROOT / "src/codex_gate20.py", ROOT / "src/diag_lewm_tests.py",
                ROOT / "docs/pc_jobs/JOB_2_prereg.md", EXT / "lewm_pusht_ckpt/config.json",
                EXT / "LeWorldModel/jepa.py", EXT / "LeWorldModel/module.py",
            )
        },
    }
    # Canonicalize tuples before comparing with a loaded JSON manifest.
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    if not smoke:
        prior = json.loads((OUT / "smoke/pool/manifest.json").read_text())
        for key in manifest.keys() - {"episodes"}:
            require(prior.get(key) == manifest[key], f"Pilot differs from the successful smoke: {key}")
        require(not ({entry["reset_seed"] for entry in prior["episodes"]}
                     & {entry["reset_seed"] for entry in episodes}), "Smoke and pilot share reset seeds")
    for name in ("pool", "nominal"):
        folder = out / name
        path = folder / "manifest.json"
        if path.exists():
            require(json.loads(path.read_text()) == manifest, f"Resume provenance mismatch in {path}")
        else:
            require(not any(folder.glob("chunk_*.npz")), f"Cannot adopt chunks without {path}")
            write_json(path, manifest)
        unexpected = {p.name for p in folder.glob("chunk_*.npz")} - {
            f"chunk_{i:03d}.npz" for i in range((len(episodes) + CHUNK - 1) // CHUNK)
        }
        require(not unexpected, f"Unexpected chunks in {folder}: {sorted(unexpected)}")


def run(out, smoke):
    import cv2
    import pygame

    start = time.monotonic()
    require(torch.cuda.is_available() and "3060 Ti" in torch.cuda.get_device_name(0),
            "Job 2 requires its WSL2 RTX 3060 Ti on CUDA device 0")
    random.seed(MASTER_SEED)
    np.random.seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    cv2.setNumThreads(1)
    pygame.display.init()

    for folder in ("pool", "nominal", "trace", "branches"):
        (out / folder).mkdir(exist_ok=True)
    packages = versions()
    source = json.loads((MIRROR_SLICE / "action_scaler.json").read_text())
    scaler = tuple(np.asarray(source[key], dtype=np.float64) for key in ("mean", "scale"))
    require(all(x.shape == (2,) and np.isfinite(x).all() for x in scaler) and (scaler[1] > 0).all()
            and source["n_samples_seen"] == 2336736, "Invalid full-mirror action scaler")
    episodes = make_cohort(smoke)
    encode = Encoder()
    prepare_manifest(out, episodes, encode, packages, scaler, smoke)
    logging.info("Strict checkpoint loaded on %s (%s)", torch.cuda.get_device_name(0), packages)
    sim = Simulator()
    try:
        traces = collect(sim, encode, out, episodes, scaler)
        replays = seed_replays(sim, encode, out, episodes, traces, smoke)
        gates = branch_gates(sim, encode, out, episodes, traces, replays, smoke)
    finally:
        sim.env.close()
        pygame.display.quit()
    encode.check_frozen()
    gates["G-law"] = law_gate(traces, smoke)
    if not smoke:
        disk_guard(out)
        gates["G-render"] = render_gate(out, episodes)
    final_free = disk_guard(out, 1024**2)
    passed = smoke or all(gate["status"] == "PASS" for gate in gates.values())
    verdict = "SMOKE_OK" if smoke else ("PASS" if passed else "STOP")
    report = {
        "verdict": verdict, "episodes_per_arm": len(episodes), "observations_per_arm": len(episodes) * FRAMES,
        "gates": gates, "collection": collection_summary(episodes, traces), "packages": packages,
        "device": torch.cuda.get_device_name(0), "batchnorm_unchanged": True,
        "elapsed_seconds": time.monotonic() - start, "free_disk_bytes": final_free,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    write_json(out / "gates.json", report)
    logging.info("%s %s", verdict, {key: gate["status"] for key, gate in gates.items()})
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--smoke", action="store_true", help="Collect 10 episodes and verify the execution path")
    stage.add_argument("--pilot", action="store_true", help="Collect 100 episodes and evaluate the registered gates")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = OUT / ("smoke" if args.smoke else "pilot")
    disk_guard(ROOT)
    if args.pilot:
        smoke = json.loads((OUT / "smoke/gates.json").read_text())
        require(smoke["verdict"] == "SMOKE_OK", "A successful Job 2 smoke is required first")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(out, args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
