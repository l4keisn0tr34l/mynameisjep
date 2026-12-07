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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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
    if inner.unwrapped.ale.getFloat("repeat_action_probability") != sticky:
        raise ValueError("Unexpected ALE sticky-action setting")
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
                and not flags[max(0, t - CONTEXT):t + HORIZON].any()]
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
        "prefix_actions": act[:max(0, start - 1)],
        "pre_context_action": int(act[start - 1]) if start else -1,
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
        # AMENDMENT 1: an object's rule may be a list of sub-rules (own crop/colours/area); their accepted components are pooled
        self.rules = [palette[name] if isinstance(palette[name], list) else [palette[name]] for name in self.names]
        for rule in [r for group in self.rules for r in group]:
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
        for i, group in enumerate(self.rules):
            found = []
            for rule in group:
                x0, y0, x1, y1 = rule["crop"]
                rgb = frame[y0:y1, x0:x1].astype(np.float32)
                diff = rgb[:, :, None] - np.asarray(rule["colors"], dtype=np.float32)
                mask = (np.square(diff).sum(-1).min(-1) <= rule["tolerance"]**2).astype("uint8")
                _, _, stats, centers = self.cv2.connectedComponentsWithStats(mask, connectivity=8)
                lo, hi = rule["area"]
                accepted = np.flatnonzero((stats[1:, 4] >= lo) & (stats[1:, 4] <= hi)) + 1
                found += [centers[j] + (x0, y0) for j in accepted]
            if len(found) == 1:
                result[i] = found[0]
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
    return np.moveaxis(np.rint(np.clip((array + 1) * 127.5, 0, 255)).astype(np.uint8), -3, -1)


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


def score_anchor(row, model, tracker, key, cal_index=None):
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


def accepted_paths(directory):
    return [path for path in sorted(directory.glob("*.npz"))
            if bool(read_shard(path)["accepted"])]


def ranked(values):
    values = np.asarray(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def spearman(x, y):
    x, y = ranked(x), ranked(y)
    if not x.std() or not y.std():
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def interval(samples, alpha=0.05):
    return np.quantile(samples, [alpha / 2, 1 - alpha / 2]).tolist() if np.isfinite(samples).all() else None


def divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, where=denominator > 0, out=np.full(numerator.shape, np.nan))


def finite(value):
    return float(value) if np.isfinite(value) else None


def ratio_ci(top, bottom, samples):
    ratios = divide(top[samples].mean(1), bottom[samples].mean(1))
    return {"estimate": finite(divide(top.mean(), bottom.mean())), "ci95": interval(ratios)}


def average_scores(rows):
    if not rows:
        return {}
    scores = {}
    field_names = ("pixel_member", "pixel_mean", "obj_member", "obj_mean", "spread", "energy",
                   "presence", "truth_presence", "position_error", "speed_error")
    for key in rows[0]:
        field = next((field for field in field_names if key.endswith(f"_{field}")), None)
        if field is None:
            continue
        # Check truth presence before the generic presence suffix.
        if key.endswith("_truth_presence"):
            field = "truth_presence"
        arr = np.stack([row[key] for row in rows])
        axes = (0, 1) if field in {"pixel_member", "obj_member", "presence", "position_error", "speed_error"} else 0
        size = np.isfinite(arr).sum(axis=axes)
        means = divide(np.nansum(arr, axis=axes), size)
        scores[key] = np.where(np.isfinite(means), means, None).tolist()
        if field == "presence":
            truth_key = key.removesuffix("_presence") + "_truth_presence"
            target = np.stack([row[truth_key] for row in rows])
            scores[key.removesuffix("_presence") + "_presence_disagreement"] = (
                arr != target[:, None]).mean(axis=(0, 1)).tolist()
        if field in {"pixel_member", "obj_member"}:
            scores[key + "_by_member"] = arr.mean(axis=0).tolist()
    return scores


def skill_check(rows, samples):
    scores = {}
    for field in ("pixel_member", "obj_member"):
        for h in (8, 16):
            loss = np.array([row[f"free_{field}"][:, h - 1].mean() for row in rows])
            for baseline in ("persist", "shuffle"):
                control = np.array([row[f"{baseline}_{field}"][:, h - 1].mean() for row in rows])
                scores[f"{field}/{h}/{baseline}"] = ratio_ci(loss, control, samples)
    passed = all(s["estimate"] is not None and s["estimate"] <= 0.95
                 and s["ci95"] is not None and s["ci95"][1] < 1 for s in scores.values())
    return passed, scores


def spread_summary(rows, samples):
    results = {}
    for h in (1, 8):
        spread = np.array([row["free_spread"][h - 1] for row in rows])
        err = np.sqrt([row["free_obj_mean"][h - 1] for row in rows])
        fixed = np.array([row["k1_fixed_obj_mean"][h - 1] for row in rows])
        ratio = ratio_ci(spread**2, fixed, samples)
        r = math.sqrt(ratio["estimate"]) if ratio["estimate"] is not None else None
        ri = [math.sqrt(v) for v in ratio["ci95"]] if ratio["ci95"] is not None else None
        si = interval(np.array([spearman(spread[s], err[s]) for s in samples]))
        status = "unresolved"
        if ri and ri[1] < 0.25:
            status = "small relative to error"
        elif ri and ri[0] >= 0.25 and si and si[0] > 0:
            status = "detectable and covaries with error"
        results[h] = {"ratio": r, "ratio_ci95": ri, "spearman": finite(spearman(spread, err)),
                      "spearman_ci95": si, "status": status}
    branches = [row for row in rows if "branch_spread" in row]
    if branches:
        left, right = np.stack([row["branch_spread"][:, 3] for row in branches]).T
        difference = left - right
        positive = int((difference > 1e-8).sum())
        negative = int((difference < -1e-8).sum())
        n = positive + negative
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(positive, negative) + 1)) / 2**n)
        relative = finite(divide(abs(difference.mean()), (left.mean() + right.mean()) / 2))
        results["left_right"] = {
            "coverage": len(branches), "positive": positive, "negative": negative, "p": p,
            "relative_difference": relative,
            "positive_test": n >= 96 and p < 0.05 / len(GAMES) and relative is not None and relative >= 0.10,
            "effect_error": np.mean([row["branch_effect_error"] for row in branches], axis=0).tolist(),
            "zero_effect_error": np.mean([row["branch_zero_error"] for row in branches], axis=0).tolist(),
        }
    return results


def accumulation(residual, choices):
    # Each episode carries its four draws and every lead into a bootstrap replicate.
    n = len(residual)
    weights = np.stack([np.bincount(v, minlength=n) for v in choices]) / n
    means = (weights @ residual.mean(1).reshape(n, -1)).reshape(-1, ATTR_LEAD, residual.shape[-1])
    squares = weights @ np.square(residual).sum(-1).mean(1)
    variance = np.maximum(squares - np.square(means).sum(-1), 0)

    def expected(keep):
        return np.square(means[:, keep].sum(1)).sum(-1) + variance[:, keep].sum(1)

    keep = np.ones(ATTR_LEAD, dtype=bool)
    total = expected(keep)
    keep[RESET_LEAD - 1] = False
    single = 1 - divide(expected(keep), total)
    keep[:RESET_LEAD] = False
    full = 1 - divide(expected(keep), total)
    return single, full


def attribution(cal, rows, samples, key, competent):
    bank = np.stack([row["tf_residual"][:, :ATTR_LEAD] for row in cal])
    choices = rng(*key, "null-bootstrap").integers(len(cal), size=(len(samples), len(cal)))
    one_null, full_null = accumulation(bank, np.vstack([np.arange(len(cal)), choices]))
    nulls = (np.maximum(one_null, full_null), full_null, one_null)
    base = np.array([r["free_obj_member"][:, ATTR_LEAD - 1].mean() for r in rows])
    losses = {arm: np.array([r[f"{arm}_obj_member"][:, -1].mean() for r in rows]) for arm in ARMS}
    refs = {context: np.sqrt(np.mean([row[f"ref_{context}"] for row in cal], axis=(0, 1)))
            for context in ("truth", "generated")}
    stable = all(distance[0] > 0.1 and np.all(distance[1:] <= 0.25 * distance[0]) for distance in refs.values())
    alpha = 0.05 / (len(ARMS) * len(GAMES))
    decisions = {}
    for arm, null in zip(ARMS, nulls):
        loss = losses[arm]
        observed = 1 - divide(loss.mean(), base.mean())
        observed_samples = 1 - divide(loss[samples].mean(1), base[samples].mean(1))
        ci = interval(observed_samples - null[1:], alpha)
        decisions[arm] = {
            "assessed": competent and ci is not None and (arm != "replace" or bool(stable)),
            "recovery": finite(observed), "recovery_ci95": interval(observed_samples),
            "null": finite(null[0]), "null_ci95": interval(null[1:]),
            "excess": finite(observed - null[0]), "excess_simultaneous_ci": ci,
        }
    full_vs_newest = ratio_ci(losses["newest"] - losses["full"], base, samples)
    return {
        "arms": decisions, "ref_pass": bool(stable),
        "ref_rms_3_40_heun20_vs_20": {name: values.tolist() for name, values in refs.items()},
        "single_step_null": finite(one_null[0]), "first_eight_null": finite(full_null[0]),
        "full_minus_newest_recovery": full_vs_newest,
    }


def score(args, env, agent, sampler_config, manifest):
    all_paths = [accepted_paths(args.output / split) for split in ("cal", "test")]
    cal_paths, test_paths = all_paths
    tracker = None
    validation = {}
    if args.palette:
        tracker = Tracker(json.loads(args.palette.read_text()), args.game)
        if not args.smoke:
            validation = tracker.validate(cal_paths, args.labels)
            atomic_write(args.output / "tracker_validation.json", validation)
            if not all(result["pass"] for result in validation.values()):
                raise RuntimeError("Tracker failed the registered calibration gate")
    if args.stage == "perturb":
        if args.game == "Boxing" or args.smoke:
            raise ValueError("RAM gain is registered only for the full Breakout and Pong protocols")
        run_perturbations(args, env, Forecast(agent, sampler_config, args.member_chunk),
                          tracker, test_paths, manifest)
        return

    lock_manifest(args.output / "score_manifest.json", manifest | {
        "member_chunk": args.member_chunk, "palette": sha256(args.palette) if tracker else None,
        "labels": sha256(args.labels) if args.labels else None,
    })
    if not all(all_paths):
        raise RuntimeError("No accepted windows in one or both splits. Run collection first.")
    model = Forecast(agent, sampler_config, args.member_chunk)
    gathered = []
    timings = []
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    for split, paths in zip(("cal", "test"), all_paths):
        outputs = []
        for i, path in enumerate(paths):
            dst = args.output / f"{split}_scores" / path.name
            if not dst.exists():
                key = (args.game, split, int(path.stem))
                start = time.perf_counter()
                out = score_anchor(read_shard(path), model, tracker, key, i if split == "cal" else None)
                elapsed = time.perf_counter() - start
                timings.append({"split": split, "attempt": path.stem, "nfe": out["nfe"], "seconds": elapsed})
                atomic_write(dst, out)
                print(f"scored {split}/{path.stem}, {elapsed:.2f}s", flush=True)
            outputs.append(read_shard(dst))
        gathered.append(outputs)

    cal, rows = gathered
    result = {"game": args.game, "smoke": args.smoke, "tracker_validation": validation,
              "cal_count": len(cal), "test_count": len(rows), "duplicate_test_windows": len(test_paths) - len({
                  trace_hash((row["obs"][:CONTEXT], row["actions"])) for row in map(read_shard, test_paths)
              }),
              "test_action_counts": np.bincount(np.concatenate([
                  read_shard(p)["actions"][CONTEXT - 1:] for p in test_paths
              ]), minlength=env.action_space.n).tolist(),
              "shuffle_unchanged": sum(int(row["shuffle_changes"] == 0) for row in rows),
              "nfe_sum": sum(int(row["nfe"]) for row in cal + rows),
              "test_curves": average_scores(rows), "validation_curves": average_scores(cal[:16])}
    if timings:
        cuda = model.device.type == "cuda"
        atomic_write(args.output / f"timing-{time.time_ns()}.json", {
            "peak_cuda_alloc_bytes": torch.cuda.max_memory_allocated(model.device) if cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(model.device) if cuda else None,
            "rows": timings,
        })
    if tracker and not args.smoke and len(rows) == 128 and len(cal) == 32:
        key = (args.game, "summary")
        samples = rng(*key, "test-bootstrap").integers(len(rows), size=(BOOTSTRAPS, len(rows)))
        passed, skill = skill_check(rows, samples)
        result.update(competent=passed, skill=skill, g2=spread_summary(rows, samples),
                      attribution=attribution(cal, rows, samples, key, passed))
    atomic_write(args.output / "summary.json", result)


def apply_ram_writes(ale, writes):
    """Apply audited per-anchor address/old/new triplets to a restored state."""
    original = ale.getRAM().copy()
    seen = set()
    for address, old, new in writes:
        if not (0 <= address < 128 and 0 <= old <= 255 and 0 <= new <= 255
                and int(original[address]) == old and address not in seen):
            raise ValueError("RAM edit does not match the audited state")
        seen.add(address)
        ale.setRAM(address, new)
    edited = ale.getRAM()
    expected = original.copy()
    for address, _, new in writes:
        expected[address] = new
    if not np.array_equal(edited, expected):
        raise RuntimeError("RAM byte write/read-back mismatch")


def qualified_perturbation(env, tracker, row, proposal):
    """Regenerate contexts after an address mapping has been qualified separately."""
    import cv2

    if not row["anchor"] >= CONTEXT or proposal.get("reason"):
        return None, proposal.get("reason", "no pre-context boundary")
    if not proposal.get("contact_free_context"):
        return None, "context contact audit missing"
    commands = np.concatenate(([int(row["pre_context_action"])], row["actions"][:CONTEXT - 1 + 16]))
    env.reset(seed=int(row["env_seed"]))
    for action in row["prefix_actions"]:
        real_step(env, action)
    state = snapshot(env)
    reference = follow(env, commands)
    assert_trace((reference[0][1:], reference[1][1:], reference[2][1:], reference[3][1:]),
                 (row["obs"][1:CONTEXT + 16], row["ram"][1:CONTEXT + 16],
                  row["reward"][:CONTEXT + 15], row["flags"][:CONTEXT + 15]),
                 "perturbation factual window")
    if not np.array_equal(reference[0][0], row["obs"][0]) or not np.array_equal(reference[1][0], row["ram"][0]):
        raise RuntimeError("Perturbation baseline starts from a different observation or RAM state")
    # TODO(DONE_4a): Supply ROM-specific ball position/velocity byte mappings and calibrated writes.
    writes = proposal["writes"]
    if not writes or all(old == new for _, old, new in writes):
        return None, "no effective byte change"
    restore(env, state)
    apply_ram_writes(env.ale, [(address, old, old) for address, old, _ in writes])
    sham = follow(env, commands)
    assert_trace(sham, reference, "perturbation sham")

    def refresh_raw(edits):
        restore(env, state)
        apply_ram_writes(env.ale, edits)
        xy = []
        for _ in range(2):
            _, _, terminated, truncated, _ = env.env.step(int(commands[0]))
            if terminated or truncated:
                return np.full((2, 2), np.nan)
            frame = env.ale.getScreenRGB().copy()
            xy.append(tracker.points(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA))[0])
        return np.asarray(xy)

    raw = refresh_raw(writes) - refresh_raw([])
    restore(env, state)
    apply_ram_writes(env.ale, writes)
    edited, _, _, flags = follow(env, commands)
    if len(edited) != len(commands) or flags.any():
        return None, "edited branch ends before the endpoint"
    x = track_stack(edited, tracker)
    y = track_stack(reference[0], tracker)
    shift = x[:CONTEXT, 0] - y[:CONTEXT, 0]
    others = x[:CONTEXT, 1:] - y[:CONTEXT, 1:]
    if not (np.isfinite(shift).all() and np.isfinite(others).all()
            and np.isfinite(raw).all() and (np.linalg.norm(others, axis=-1) <= 1).all()):
        return None, "invisible object or non-ball motion"
    if (not np.all(np.linalg.norm(np.diff(x[:CONTEXT, 0], n=2, axis=0), axis=-1) <= 1.5)
            or not np.all(np.linalg.norm(np.diff(y[:CONTEXT, 0], n=2, axis=0), axis=-1) <= 1.5)):
        return None, "non-smooth context motion"
    velocity = np.diff(shift, axis=0)
    amp = proposal["amplitude"]
    tolerance = max(0.5, abs(amp) * 0.25)
    if proposal["kind"] == "position":
        valid = (abs(raw[0, 0] - amp) <= tolerance and abs(shift[0, 0] - amp) <= tolerance
                 and abs(shift[0, 1]) <= 1 and np.max(np.linalg.norm(velocity, axis=-1)) <= 0.5)
        input_size = np.linalg.norm(shift[-1])
    else:
        valid = (abs(4 * (raw[1, 0] - raw[0, 0]) - amp) <= tolerance
                 and abs(velocity[0, 0] - amp) <= tolerance and abs(velocity[0, 1]) <= 1
                 and np.linalg.norm(shift[0] - velocity[0]) <= 1)
        input_size = np.linalg.norm(velocity[-1])
    if not valid or input_size < 0.5:
        return None, "render/kinematic consistency check failed"
    return (edited, x[CONTEXT:, 0] - y[CONTEXT:, 0], float(input_size)), None


def run_perturbations(args, env, model, tracker, paths, manifest):
    doc = json.loads(args.ram_edits.read_text())
    if (doc["rom_sha256"] != manifest["rom_sha256"] or not doc["mapping_source"]
            or not doc["calibration_record"] or len(paths) != 128):
        raise ValueError("Need ROM-matched mapping, calibration provenance and the full test split")
    lock_manifest(args.output / "perturb_manifest.json", manifest | {
        "edits": sha256(args.ram_edits), "palette": sha256(args.palette),
        "labels": sha256(args.labels), "member_chunk": args.member_chunk,
    })
    entries = {row["attempt"]: row["cells"] for row in doc["episodes"]}
    if set(entries) != {path.stem for path in paths} or len(entries) != len(doc["episodes"]):
        raise ValueError("RAM edit ledger needs one row per retained test episode")
    cells = [(kind, sign * value) for kind, levels in (("position", (1, 2, 4)), ("velocity", (0.5, 1, 2)))
             for value in levels for sign in (-1, 1)]
    groups = {cell: [] for cell in cells}
    rejected = {cell: {} for cell in cells}
    for path in paths:
        if all(len(group) >= 64 for group in groups.values()):
            break
        row = read_shard(path)
        proposals = {(p["kind"], p["amplitude"]): p for p in entries[path.stem]}
        if set(proposals) != set(cells) or len(proposals) != len(entries[path.stem]):
            raise ValueError(f"Need every signed RAM cell with writes or rejection reason for {path.stem}")
        baseline = None
        for cell in cells:
            if len(groups[cell]) >= 64:
                continue
            kind, amp = cell
            target = args.output / "perturb" / f"{path.stem}_{kind}_{amp}.npz"
            if not target.exists():
                fixture, reason = qualified_perturbation(env, tracker, row, proposals[cell])
                out = {"reason": reason or ""}
                if fixture is not None:
                    edited, true_delta, input_size = fixture
                    key = (args.game, "perturb", int(path.stem))
                    obs, act = tensors(row, model.device)
                    if baseline is None:
                        forecast = model.roll(obs, act, key, 16, MEMBERS)
                        baseline = track_stack(model_rgb(forecast), tracker)[..., 0, :]
                    forecast = model.roll(pixels(edited, model.device), act, key, 16, MEMBERS)
                    delta = track_stack(model_rgb(forecast), tracker)[..., 0, :] - baseline
                    out.update(true=true_delta, model=delta, input_size=input_size)
                atomic_write(target, out)
            out = read_shard(target)
            reason = str(out["reason"])
            if reason:
                rejected[cell][reason] = rejected[cell].get(reason, 0) + 1
            else:
                groups[cell].append(out)
    summary = {}
    for cell, records in groups.items():
        label = f"{cell[0]}/{cell[1]}"
        summary[label] = {"accepted": len(records), "rejected": rejected[cell]}
        if records:
            summary[label]["leads"] = gain_summary(records, (args.game, *cell))
    atomic_write(args.output / "perturb_summary.json", summary)


def gain_summary(records, key):
    result = {}
    for h in (1, 4, 8, 16):
        real = np.stack([r["true"][h - 1] for r in records])
        model = np.stack([r["model"][:, h - 1] for r in records])
        visible = np.isfinite(model).all(-1)
        keep = np.isfinite(real).all(-1) & (visible.sum(-1) >= 6)
        observed = int(keep.sum())
        coverage = observed / len(records)
        result[h] = out = {"eligible": observed, "coverage": coverage}
        if observed == 0:
            continue
        d = np.array([r["input_size"] for r in records])[keep]
        real, model, visible = real[keep], model[keep], visible[keep]
        pred_mean = np.where(visible[..., None], model, 0).sum(1) / visible.sum(1)[:, None]
        true_gain = np.linalg.norm(real, axis=-1) / d
        mean_gain = np.linalg.norm(pred_mean, axis=-1) / d
        member_gain = np.linalg.norm(model, axis=-1) / d[:, None]
        residual_sq = np.sum(np.square(model - real[:, None]), axis=-1) / d[:, None]**2
        stats = {"true_gain": true_gain, "member_gain": np.nanmean(member_gain, axis=1),
                 "mean_vector_gain": mean_gain, "vector_rms_error": np.nanmean(residual_sq, axis=1)}
        indices = rng(*key, "gain-bootstrap", h).integers(observed, size=(BOOTSTRAPS, observed))
        can_infer = observed >= 48 and coverage >= 0.8
        for name, values in stats.items():
            means = values[indices].mean(1)
            estimate = values.mean()
            if name == "vector_rms_error":
                means, estimate = np.sqrt(means), math.sqrt(estimate)
            out[name] = {"estimate": float(estimate), "ci95": interval(means) if can_infer else None}
        if true_gain.mean() >= 0.1:
            ratio = ratio_ci(mean_gain, true_gain, indices)
            if not can_infer:
                ratio["ci95"] = None
            ci = ratio["ci95"]
            ratio["exploratory_flag"] = bool(h == 8 and ci and
                ((ratio["estimate"] > 1.25 and ci[0] > 1) or (ratio["estimate"] < 0.8 and ci[1] < 1)))
            out["gain_ratio"] = ratio
        else:
            difference = mean_gain - true_gain
            out["absolute_gain_difference"] = {
                "estimate": float(difference.mean()),
                "ci95": interval(difference[indices].mean(1)) if can_infer else None,
            }
    return result


def smoke_env(args, env, config, device):
    from envs import make_atari_env

    wrapped = make_atari_env(num_envs=1, device=device, **config)
    try:
        for i in range(8):
            trial = seed(args.game, "wrapper-smoke", i)
            raw, _ = env.reset(seed=trial)
            norm, _ = wrapped.reset(seed=[trial])
            torch.testing.assert_close(norm, pixels(raw[None], device), atol=0, rtol=0)
            for action in [1] + [0] * 15:
                rgb, _, reward, flags = real_step(env, action)
                if flags.any():
                    break
                norm, rew, end, trunc, _ = wrapped.step(torch.tensor([action], device=device))
                torch.testing.assert_close(norm, pixels(rgb[None], device), atol=0, rtol=0)
                if rew.item() != reward or end.item() or trunc.item():
                    raise RuntimeError("Wrapper nonterminal reward/flag mismatch")
            else:
                return
        raise RuntimeError("Wrapper smoke needs 16 consecutive nonterminal decisions")
    finally:
        wrapped.close()


def verdict(root):
    summaries = {}
    for game in GAMES:
        path = root / game / "summary.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if not row["smoke"] and "attribution" in row:
                summaries[game] = row["attribution"]["arms"]
    assessed = {(game, name): value["excess_simultaneous_ci"]
                for game, arms in summaries.items() for name, value in arms.items() if value["assessed"]}
    positive = [list(key) for key, ci in assessed.items() if ci[0] > 0.10]
    if positive:
        state = "fixable defect exists"
    elif len(assessed) == len(GAMES) * len(ARMS) and all(ci[1] < 0.10 for ci in assessed.values()):
        state = "no fixable sampler/exposure defect at the registered margin"
    else:
        state = "inconclusive"
    out = {"decision": state, "positive": positive, "assessed": len(assessed)}
    atomic_write(root / "decision.json", out)
    print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("collect", "score", "sticky", "perturb", "decision"), required=True)
    parser.add_argument("--game", choices=GAMES)
    parser.add_argument("--diamond", type=Path, help="DIAMOND source checkout")
    parser.add_argument("--assets", type=Path, help="Local atari_100k directory containing config/ and models/")
    parser.add_argument("--output", required=True, type=Path, help="Run root, with one subdirectory per game")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--member-chunk", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--palette", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--ram-edits", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--root-seed", type=int, default=32004, help="AMENDMENT 1: new seed namespace for fresh calibration games")
    args = parser.parse_args()
    global ROOT_SEED
    ROOT_SEED = args.root_seed
    args.output = args.output.resolve()
    if args.stage == "decision":
        verdict(args.output)
        return
    if not all((args.game, args.diamond, args.assets)):
        parser.error("--game, --diamond and --assets are required")
    if args.stage in ("score", "perturb") and not args.smoke and not (args.palette and args.labels):
        parser.error("Full physical scoring requires --palette and --labels")
    if args.stage == "perturb" and not args.ram_edits:
        parser.error("The perturb stage requires a qualified --ram-edits ledger")
    args.diamond = args.diamond.resolve()
    args.assets = args.assets.resolve()
    args.output /= args.game
    sys.path.insert(0, str(args.diamond / "src"))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(ROOT_SEED)
    np.random.seed(ROOT_SEED)
    torch.manual_seed(ROOT_SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)

    with torch.inference_mode():
        execute(args, device)


def execute(args, device):
    from importlib import metadata

    from agent import Agent
    import ale_py
    from hydra.utils import instantiate
    from models.diffusion import DiffusionSamplerConfig
    from omegaconf import OmegaConf

    supplied = {
        "agent": args.assets / "config/agent/default.yaml", "env": args.assets / "config/env/atari.yaml",
        "checkpoint": args.assets / "models" / f"{args.game}.pt",
        "trainer": args.diamond / "config/trainer.yaml",
    }
    cfg = OmegaConf.create({part: OmegaConf.load(supplied[part]) for part in ("agent", "env")})
    cfg.env.train.id = f"{args.game}NoFrameskip-v4"
    if cfg.env.train.size != 64 or not cfg.env.train.done_on_life_loss:
        raise ValueError("Unexpected published train preprocessing")
    sampler_dict = OmegaConf.to_container(
        OmegaConf.load(supplied["trainer"]).world_model_env.diffusion_sampler, resolve=False)
    sampler_dict.pop("_target_")
    if sampler_dict["s_tmax"] == '${eval:\'float("inf")\'}':
        sampler_dict["s_tmax"] = math.inf
    sampler_config = DiffusionSamplerConfig(**sampler_dict)
    if (sampler_config.num_steps_denoising, sampler_config.order, sampler_config.s_churn,
            sampler_config.sigma_min, sampler_config.sigma_max, sampler_config.rho) != (3, 1, 0, 0.002, 5, 7):
        raise ValueError("Unexpected DIAMOND sampler configuration")

    env = create_env(args.game, cfg.env.train)
    try:
        names = env.unwrapped.get_action_meanings()
        rom = Path(ale_py.roms.get_rom_path(env.unwrapped._game))
        sources = ("src/agent.py", "src/envs/env.py", "src/envs/atari_preprocessing.py",
                   "src/models/diffusion/diffusion_sampler.py", "src/models/diffusion/denoiser.py",
                   "src/models/diffusion/inner_model.py", "src/models/actor_critic.py")
        manifest = {
            "game": args.game, "root_seed": ROOT_SEED, "device": str(device), "smoke": args.smoke,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "versions": {package: metadata.version(package) for package in (
                "torch", "numpy", "gymnasium", "ale-py", "opencv-python", "hydra-core"
            )},
            "rom_sha256": sha256(rom), "probe_sha256": sha256(Path(__file__)),
            "input_sha256": {name: sha256(path) for name, path in supplied.items()},
            "diamond_source_sha256": {path: sha256(args.diamond / path) for path in sources},
            "actions": names, "train_env": OmegaConf.to_container(cfg.env.train, resolve=True),
            "sampler": {k: (str(v) if isinstance(v, float) and not math.isfinite(v) else v)
                        for k, v in sampler_dict.items()},
        }
        lock_manifest(args.output / "manifest.json", manifest)
        if args.stage == "sticky":
            sticky_check(args, cfg.env.train, names)
            return

        agent = Agent(instantiate(cfg.agent, num_actions=len(names))).to(device).eval()
        agent.load(supplied["checkpoint"], load_denoiser=args.stage != "collect", load_rew_end_model=False,
                   load_actor_critic=args.stage == "collect")
        if agent.denoiser.cfg.inner_model.num_steps_conditioning != CONTEXT:
            raise ValueError("Unexpected DIAMOND conditioning length")
        if args.stage == "collect":
            if args.smoke:
                smoke_env(args, env, cfg.env.train, device)
            collect(args, env, agent.actor_critic, names)
        else:
            score(args, env, agent, sampler_config, manifest)
    finally:
        env.close()


if __name__ == "__main__":
    main()
