"""Headless inference-only probe for the released Atari-100k DIAMOND agents.

See docs/pc_jobs/JOB_4b_prereg.md. Runtime integration needs DONE_4a and PC smoke.
Use only the trusted, locally provisioned checkpoint/config/ROM for each game.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch


GAMES = ("Breakout", "Pong", "Boxing")
ROOT_SEED = 32004
CONTEXT = 4
HORIZON = 32
RESET_LEAD = 8
ATTR_LEAD = 16
BRANCH_LEAD = 8
MEMBERS = 8
ATTEMPTS = 512
MAX_EPISODE = 4096
SWEEP = (1, 2, 3, 5, 10, 20)
OBJECTS = {
    "Breakout": ("ball", "paddle"),
    "Pong": ("ball", "left_paddle", "right_paddle"),
    "Boxing": ("white_player", "black_player"),
}
ARMS = ("newest", "full", "replace")
BOOTSTRAPS = 10_000


def seed(*key):
    payload = repr((ROOT_SEED, *key)).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**31)


def rng(*key):
    return np.random.default_rng(seed(*key))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if sys.version_info >= (3, 11) else hash_stream(stream)


def hash_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if isinstance(value, dict) and path.suffix == ".npz":
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **value)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def lock_manifest(path, manifest):
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Inputs differ from {path}. Use a fresh output directory.")
    if not path.exists():
        atomic_write(path, manifest)


def read_shard(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def pixels(frames, device):
    return torch.as_tensor(frames, device=device).float().div(255).mul(2).sub(1).movedim(-1, -3).contiguous()


def create_env(game, config, sticky=0.0):
    import gymnasium as gym
    from envs.atari_preprocessing import AtariPreprocessing

    inner = gym.make(
        config.id, full_action_space=False, frameskip=1, render_mode="rgb_array",
        max_episode_steps=config.max_episode_steps,
        repeat_action_probability=sticky,
    )
    if config.id != f"{game}NoFrameskip-v4" or inner.unwrapped._frameskip != 1:
        raise ValueError("Unexpected ALE registration or emulator repeat")
    return AtariPreprocessing(inner, noop_max=30, frame_skip=4, screen_size=config.size)


def time_limits(env):
    from gymnasium.wrappers import TimeLimit

    wrappers = []
    current = env.env
    while current is not current.unwrapped:
        if isinstance(current, TimeLimit):
            wrappers.append(current)
        current = current.env
    return wrappers


def snapshot(env, include_rng=True):
    return (
        env.ale.cloneState(include_rng=include_rng),
        tuple(buffer.copy() for buffer in env.obs_buffer),
        env.lives, env.game_over,
        tuple(wrapper._elapsed_steps for wrapper in time_limits(env)),
        copy.deepcopy(env.unwrapped.np_random.bit_generator.state),
    )


def restore(env, state, restore_numpy=True):
    emulator, buffers, env.lives, env.game_over, elapsed, numpy_state = state
    env.ale.restoreState(emulator)
    for dest, src in zip(env.obs_buffer, buffers):
        np.copyto(dest, src)
    for wrapper, steps in zip(time_limits(env), elapsed):
        wrapper._elapsed_steps = steps
    if restore_numpy:
        env.unwrapped.np_random.bit_generator.state = copy.deepcopy(numpy_state)


def real_step(env, action):
    frame, reward, term, trunc, info = env.step(int(action))
    return frame.copy(), env.ale.getRAM().copy(), float(reward), np.array(
        [term, trunc, info["life_loss"]], dtype=bool
    )


def follow(env, actions):
    rows = []
    for action in actions:
        rows.append(real_step(env, action))
        if rows[-1][-1].any():
            break
    return tuple(np.asarray(items) for items in zip(*rows))


def assert_trace(actual, expected, label):
    for field, got, want in zip(("RGB", "RAM", "reward", "flags"), actual, expected):
        if not np.array_equal(got, want):
            shared = min(len(got), len(want))
            first = next((i + 1 for i in range(shared)
                          if not np.array_equal(got[i], want[i])), shared + 1)
            raise RuntimeError(f"{label}: {field} differs at decision {first}")


@torch.inference_mode()
def collect_episode(env, actor, names, key, smoke):
    env_seed = seed(*key, "ale")
    policy = rng(*key, "policy")
    t0 = int(rng(*key, "lattice").integers(3, 19))
    obs, _ = env.reset(seed=env_seed)
    frames, ram = [obs.copy()], [env.ale.getRAM().copy()]
    actions, rewards, flags, candidates = [], [], [], {}
    hx = tuple(torch.zeros(1, actor.lstm_dim, device=actor.device) for _ in range(2))
    for t in range(MAX_EPISODE):
        if t >= t0 and (t - t0) % 16 == 0:
            candidates[t] = snapshot(env)
        logits, _, hx = actor.predict_act_value(pixels(frames[-1][None], actor.device), hx)
        probabilities = logits.double().softmax(-1)[0].cpu().numpy()
        action = int(policy.choice(len(names), p=probabilities))
        if policy.random() < 0.01:
            action = int(policy.integers(len(names)))
        nxt, bytes_, reward, dead = real_step(env, action)
        frames.append(nxt)
        ram.append(bytes_)
        actions.append(action)
        rewards.append(reward)
        flags.append(dead)
        if dead[0] or dead[1]:
            break
        if dead[2]:
            hx = tuple(torch.zeros_like(state) for state in hx)
    length = len(actions)
    flags = np.asarray(flags)
    rejected = {"accepted": False, "length": length, "env_seed": env_seed}
    if (not flags[-1, :2].any() and not smoke) or length < (HORIZON + CONTEXT - 1 if smoke else 100):
        return rejected | {"reason": "episode length or cap"}
    eligible = [t for t in candidates if t + HORIZON <= length
                and not flags[t - CONTEXT + 1:t + HORIZON].any()]
    if not eligible:
        return rejected | {"reason": "no eligible window"}
    t = int(rng(*key, "anchor").choice(eligible))
    start, stop = t - CONTEXT + 1, t + HORIZON
    act = np.asarray(actions)
    factual = act[t:stop]
    expected = (np.asarray(frames[t + 1:stop + 1]), np.asarray(ram[t + 1:stop + 1]),
                np.asarray(rewards[t:stop]), flags[t:stop])
    for repeat in range(2):
        restore(env, candidates[t])
        assert_trace(follow(env, factual), expected, f"{key} factual restore {repeat + 1}")

    branch_actions, branch_frames, valid = [], [], True
    for name in ("LEFT", "RIGHT"):
        branch = factual[:BRANCH_LEAD].copy()
        branch[0] = names.index(name)
        restore(env, candidates[t])
        rgb, _, _, dead = follow(env, branch)
        valid &= len(rgb) == BRANCH_LEAD and not dead.any()
        branch_actions.append(branch)
        branch_frames.append(rgb)
    return {
        "accepted": True, "env_seed": env_seed, "length": length, "anchor": t,
        "obs": np.asarray(frames[start:stop + 1]), "ram": np.asarray(ram[start:stop + 1]),
        "actions": act[start:stop], "reward": np.asarray(rewards[start:stop]),
        "flags": flags[start:stop], "branch_valid": valid,
        "branch_actions": np.asarray(branch_actions),
        "branch_obs": np.asarray(branch_frames) if valid else np.empty(0, dtype=np.uint8),
    }


def collect(args, env, actor, names):
    for split, wanted in (("cal", 2 if args.smoke else 32), ("test", 2 if args.smoke else 128)):
        count = 0
        for attempt in range(ATTEMPTS):
            key = (args.game, split, attempt)
            path = args.output / split / f"{attempt:04d}.npz"
            if path.exists():
                approved = bool(read_shard(path)["accepted"])
            else:
                episode = collect_episode(env, actor, names, key, args.smoke)
                atomic_write(path, episode)
                approved = bool(episode["accepted"])
                print(f"{split} {attempt}: {count + approved}/{wanted}", flush=True)
            count += approved
            if count == wanted:
                break
        if count < wanted:
            print(f"{split} shortfall: {count}/{wanted}", flush=True)


def sticky_check(args, config, names):
    env = create_env(args.game, config, sticky=0.25)
    key = (args.game, "sticky")
    original_seed = seed(*key, "source")
    command = [names.index("FIRE")] + [names.index(d) for d in ("LEFT", "RIGHT") * 16]
    try:
        env.reset(seed=original_seed)
        full, partial = snapshot(env), snapshot(env, include_rng=False)
        traces = {"full": [], "partial": []}
        for label, state in (("full", full), ("partial", partial)):
            for i in range(16):
                env.reset(seed=seed(*key, "destination", i))
                restore(env, state, restore_numpy=False)
                traces[label].append(trace_hash(follow(env, command)))
        env.reset(seed=original_seed)
        restore(env, full)
        before = trace_hash(follow(env, command))
        # The preceding branch sets the action latch before the second restore.
        restore(env, full)
        after = trace_hash(follow(env, command))
        atomic_write(args.output / "sticky.json", {
            "full_distinct": len(set(traces["full"])),
            "partial_distinct": len(set(traces["partial"])),
            "same_instance_equal": before == after,
            "traces": traces,
        })
    finally:
        env.close()


def trace_hash(trace):
    digest = hashlib.sha256()
    for field in trace:
        digest.update(str(field.shape).encode())
        digest.update(field.tobytes())
    return digest.hexdigest()


class Tracker:
    def __init__(self, palette, game):
        import cv2

        if set(palette) != set(OBJECTS[game]):
            raise ValueError(f"Tracker needs exactly {OBJECTS[game]}")
        self.cv2 = cv2
        self.names = OBJECTS[game]
        self.rules = [palette[name] for name in self.names]
        for rule in self.rules:
            x0, y0, x1, y1 = rule["crop"]
            colors = np.asarray(rule["colors"])
            lo, hi = rule["area"]
            if not (0 <= x0 < x1 <= 64 and 0 <= y0 < y1 <= 64
                    and colors.ndim == 2 and colors.shape[1] == 3 and colors.size
                    and np.all((0 <= colors) & (colors <= 255))
                    and 0 <= rule["tolerance"] <= 255 and 1 <= lo <= hi <= 4096):
                raise ValueError(f"Invalid tracker rule {rule}")

    def points(self, frame):
        result = np.full((len(self.rules), 2), np.nan)
        for i, rule in enumerate(self.rules):
            x0, y0, x1, y1 = rule["crop"]
            rgb = frame[y0:y1, x0:x1].astype(np.float32)
            diff = rgb[:, :, None] - np.asarray(rule["colors"], dtype=np.float32)
            mask = (np.square(diff).sum(-1).min(-1) <= rule["tolerance"]**2).astype("uint8")
            _, _, stats, centers = self.cv2.connectedComponentsWithStats(mask, connectivity=8)
            lo, hi = rule["area"]
            accepted = np.flatnonzero((stats[1:, 4] >= lo) & (stats[1:, 4] <= hi)) + 1
            if accepted.size == 1:
                result[i] = centers[accepted[0]] + (x0, y0)
        return result

    def encode(self, points):
        visible = np.isfinite(points).all(-1, keepdims=True)
        values = np.concatenate([points - 32, np.full_like(visible, 16, dtype=float)], axis=-1)
        return np.where(visible, values, 0).reshape(*points.shape[:-2], -1) / math.sqrt(len(self.rules))

    def validate(self, paths, labels_path):
        labels = json.loads(labels_path.read_text())
        target_leads = (0, 4, 8, 16, 32)
        expected = {(path.stem, h) for path in paths[16:32] for h in target_leads}
        seen = {(row["attempt"], row["lead"]) for row in labels}
        if seen != expected or len(labels) != len(expected) or len(expected) != 80:
            raise ValueError("Need five independently labeled frames from each of calibration anchors 17–32")
        cache = {p.stem: read_shard(p)["obs"] for p in paths[16:32]}
        predicted, truth = [], []
        for row in labels:
            predicted.append(self.points(cache[row["attempt"]][CONTEXT - 1 + row["lead"]]))
            truth.append([row[name] if row[name] is not None else [np.nan, np.nan] for name in self.names])
        predicted, truth = np.asarray(predicted), np.asarray(truth)
        true_visible = np.isfinite(truth).all(-1)
        pred_visible = np.isfinite(predicted).all(-1)
        both = true_visible & pred_visible
        checks = {}
        for i, name in enumerate(self.names):
            n = int(true_visible[:, i].sum())
            precision = float(both[:, i].sum() / max(1, pred_visible[:, i].sum()))
            recall = float(both[:, i].sum() / max(1, n))
            distance = np.linalg.norm((predicted - truth)[both[:, i], i], axis=-1)
            median, p90 = np.quantile(distance, (0.5, 0.9)).tolist() if distance.size else (None, None)
            checks[name] = {"label_visible": n, "precision": precision, "recall": recall,
                            "median_px": median, "p90_px": p90, "pass": bool(
                                n >= 20 and precision >= 0.9 and recall >= 0.9
                                and median is not None and median <= 1.5 and p90 <= 3)}
        return checks


class Forecast:
    def __init__(self, agent, sampler_config, chunk):
        from dataclasses import replace
        from models.diffusion import DiffusionSampler

        self.device = agent.device
        self.chunk = chunk
        self.samplers = {(k, order): DiffusionSampler(agent.denoiser, replace(
            sampler_config, num_steps_denoising=k, order=order
        )) for k, order in [(k, 1) for k in (*SWEEP, 40)] + [(20, 2)]}
        self.nfe = 0

    def step(self, history, actions, key, lead, k, order=1):
        chunks = []
        number = len(history)
        devices = [self.device.index] if self.device.type == "cuda" else []
        for start in range(0, number, self.chunk):
            obs = history[start:start + self.chunk].contiguous()
            act = actions.expand(len(obs), -1).contiguous()
            stream = seed(*key, "model", lead, start)
            with torch.random.fork_rng(devices=devices):
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(stream)
                else:
                    torch.random.default_generator.manual_seed(stream)
                frame, _ = self.samplers[k, order].sample(obs, act)
            chunks.append(frame)
        self.nfe += number * (k if order == 1 else 2 * k - 1)
        return torch.cat(chunks)

    def roll(self, obs, actions, key, steps, members, k=3, *,
             teacher=False, lead_start=1, history=None):
        if history is None:
            history = obs[:CONTEXT].unsqueeze(0).expand(members, -1, -1, -1, -1)
        predictions = []
        for lead in range(lead_start, lead_start + steps):
            offset = lead - 1
            if teacher:
                history = obs[offset:offset + CONTEXT].unsqueeze(0).expand_as(history)
            prediction = self.step(history, actions[offset:offset + CONTEXT], key, lead, k)
            predictions.append(prediction.cpu().numpy())
            history = torch.cat((history[:, 1:], prediction[:, None]), dim=1)
        return np.stack(predictions, axis=1)


def track_stack(array, tracker):
    dims = array.shape[:-3]
    frames = array.reshape(-1, *array.shape[-3:])
    coords = np.stack([tracker.points(frame) for frame in frames])
    return coords.reshape(*dims, *coords.shape[1:])


def model_rgb(array):
    return np.rint(np.clip((array + 1) * 127.5, 0, 255)).astype(np.uint8).swapaxes(-3, -2).swapaxes(-1, -2)


def endpoint(pred, truth, tracker):
    residual = (pred - truth) * 0.5
    out = {"pixel_member": np.square(residual).mean(axis=(-3, -2, -1)),
           "pixel_mean": np.square(residual.mean(axis=0)).mean(axis=(-3, -2, -1))}
    if tracker is None:
        return out
    y = track_stack(model_rgb(truth), tracker)
    x = track_stack(model_rgb(pred), tracker)
    xp, yp = tracker.encode(x), tracker.encode(y)
    error = xp - yp
    pair = xp[:, None] - xp[None, :]
    present = np.isfinite(x).all(-1)
    target_present = np.isfinite(y).all(-1)
    out.update(
        obj_member=np.square(error).sum(-1),
        obj_mean=np.square(error.mean(axis=0)).sum(-1),
        spread=np.sqrt(np.var(xp, axis=0, ddof=1).sum(-1)) if len(xp) > 1 else np.zeros(xp.shape[1]),
        energy=np.linalg.norm(error, axis=-1).mean(0)
        - np.linalg.norm(pair, axis=-1).sum(axis=(0, 1)) / max(1, 2 * len(xp) * (len(xp) - 1)),
        presence=present, truth_presence=target_present,
        position_error=np.linalg.norm(x - y, axis=-1),
        speed_error=np.abs(np.linalg.norm(np.diff(x, axis=1), axis=-1)
                           - np.linalg.norm(np.diff(y, axis=0), axis=-1)),
        residual=error,
    )
    return out


def add_metrics(target, name, metrics, *, keep_residual=False):
    for field, value in metrics.items():
        if field != "residual" or keep_residual:
            target[f"{name}_{field}"] = value


def tensors(row, device):
    return pixels(row["obs"], device), torch.as_tensor(row["actions"], device=device)


def score_anchor(row, model, tracker, key, cal_index=None, smoke=False):
    obs, actions = tensors(row, model.device)
    truth = obs[CONTEXT:].cpu().numpy()
    cal = cal_index is not None
    members = 4 if cal else MEMBERS
    before = model.nfe
    result = {}
    tf = model.roll(obs, actions, key, HORIZON, members, teacher=True)
    add_metrics(result, "tf", endpoint(tf, truth, tracker), keep_residual=cal)

    need_free = not cal or cal_index < 16 or tracker is not None
    free = model.roll(obs, actions, key, HORIZON, members) if need_free else None
    if need_free:
        if not np.allclose(tf[:, 0], free[:, 0], rtol=0, atol=1e-6):
            raise RuntimeError(f"{key}: teacher-forced/free lead-one mismatch")
        add_metrics(result, "free", endpoint(free, truth, tracker))
    if cal and cal_index == 0:
        again = model.roll(obs, actions, key, 1, members)
        if not np.allclose(tf[:, 0], again[:, 0], rtol=0, atol=1e-6):
            raise RuntimeError("Same-seed sampler is not repeatable")
        identity = endpoint(truth[None], truth, tracker)
        if identity["pixel_member"].any() or (tracker and identity["obj_member"].any()):
            raise RuntimeError("Identity loss is nonzero")

    if cal and cal_index < 16:
        for k in SWEEP:
            for forced, name in ((False, "free"), (True, "tf")):
                reference = tf if forced else free
                prediction = reference[:, :16] if k == 3 else model.roll(
                    obs, actions, key, 16, members, k, teacher=forced)
                add_metrics(result, f"sweep_{k}_{name}", endpoint(prediction, truth[:16], tracker))
    if cal and tracker:
        j = RESET_LEAD - 1
        command = actions[j:j + CONTEXT]
        histories = (obs[j:j + CONTEXT].unsqueeze(0).expand(members, -1, -1, -1, -1),
                     torch.as_tensor(free[:, j - CONTEXT:j], device=model.device))
        for name, history in zip(("truth", "generated"), histories):
            predictions = {}
            for k, order in ((3, 1), (20, 1), (40, 1), (20, 2)):
                pred = model.step(history, command, key, RESET_LEAD, k, order).cpu().numpy()
                predictions[k, order] = tracker.encode(track_stack(model_rgb(pred), tracker))
            pivot = predictions[20, 1]
            result[f"ref_{name}"] = np.stack([
                np.square(predictions[pair] - pivot).sum(-1) for pair in ((3, 1), (40, 1), (20, 2))
            ], axis=-1)

    if not cal:
        run_test_arms(row, model, tracker, key, obs, actions, free, truth, result)
    result["nfe"] = model.nfe - before
    return result


def run_test_arms(row, model, tracker, key, obs, actions, free, truth, result):
    members = MEMBERS
    k1 = model.roll(obs, actions, key, HORIZON, members, k=1)
    add_metrics(result, "k1", endpoint(k1, truth, tracker))
    add_metrics(result, "k1_fixed", endpoint(k1[:1], truth, tracker))
    persist = np.broadcast_to(obs[CONTEXT - 1].cpu().numpy(), (1, *truth.shape))
    add_metrics(result, "persist", endpoint(persist, truth, tracker))

    shuffled = row["actions"].copy()
    future = shuffled[CONTEXT - 1:]
    permuted = rng(*key, "shuffle").permutation(future)
    if np.array_equal(permuted, future) and len(np.unique(future)) > 1:
        permuted = np.roll(future, 1)
    result["shuffle_changes"] = int(np.count_nonzero(permuted != future))
    future[:] = permuted
    shuffled_model = model.roll(obs, torch.as_tensor(shuffled, device=model.device), key, HORIZON, members)
    add_metrics(result, "shuffle", endpoint(shuffled_model, truth, tracker))

    r = RESET_LEAD
    post = torch.as_tensor(free[:, r - CONTEXT:r], device=model.device)
    real = obs[r:r + CONTEXT].unsqueeze(0).expand_as(post)
    prior = torch.as_tensor(free[:, r - CONTEXT - 1:r - 1], device=model.device)
    same = model.step(prior, actions[r - 1:r - 1 + CONTEXT], key, r, 3)
    if not np.allclose(same.cpu().numpy(), free[:, r - 1], rtol=0, atol=1e-6):
        raise RuntimeError(f"{key}: pre-intervention transition differs")
    refined = model.step(prior, actions[r - 1:r - 1 + CONTEXT], key, r, 20)
    histories = (torch.cat((post[:, :-1], real[:, -1:]), dim=1), real,
                 torch.cat((post[:, :-1], refined[:, None]), dim=1))
    for arm, history in zip(ARMS, histories):
        forecast = model.roll(obs, actions, key, ATTR_LEAD - r, members, lead_start=r + 1, history=history)
        add_metrics(result, arm, endpoint(forecast, truth[r:ATTR_LEAD], tracker))

    if tracker and row["branch_valid"]:
        branch_targets = pixels(row["branch_obs"], model.device).cpu().numpy()
        spread, predicted, observed = [], [], []
        for i in range(2):
            branch = np.concatenate((row["actions"][:CONTEXT - 1], row["branch_actions"][i]))
            prediction = model.roll(obs, torch.as_tensor(branch, device=model.device), key, BRANCH_LEAD, members)
            metric = endpoint(prediction, branch_targets[i], tracker)
            spread.append(metric["spread"])
            yp = tracker.encode(track_stack(model_rgb(branch_targets[i]), tracker))
            observed.append(yp)
            predicted.append(yp + metric["residual"].mean(0))
        action_effect = observed[0] - observed[1]
        result["branch_spread"] = np.asarray(spread)
        result["branch_effect_error"] = np.square(predicted[0] - predicted[1] - action_effect).sum(-1)
        result["branch_zero_error"] = np.square(action_effect).sum(-1)
