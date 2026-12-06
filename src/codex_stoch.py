"""CPU x-prediction flow matching for the stochastic position oracle."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stoch import NB, Q, sim


TRAIN_FRAMES = 40
LOW, HIGH = 0.05, 0.95
TURN_COS = np.cos(np.pi / 6)


def windows(paths, offsets, length):
    return paths[np.arange(len(paths))[:, None], offsets[:, None] + np.arange(length)]


def observed_velocity(context):
    position = context[:, 1]
    velocity = position - context[:, 0]
    hit = ((position <= LOW + 1e-6) & (velocity < 0)) | (
        (position >= HIGH - 1e-6) & (velocity > 0)
    )
    return torch.where(hit, -velocity, velocity)


class Flow(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", scale)
        self.net = nn.Sequential(
            nn.Linear(13, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2),
        )

    def condition(self, context):
        position = context[:, 1]
        velocity = observed_velocity(context)
        direction = velocity / self.scale
        norm = direction.norm(dim=-1, keepdim=True)
        fallback = direction.new_tensor([1.0, 0.0])
        parallel = torch.where(norm > 1e-6, direction / norm.clamp_min(1e-6), fallback)
        perpendicular = torch.stack((-parallel[..., 1], parallel[..., 0]), dim=-1)
        rotation = torch.stack((parallel, perpendicular), dim=-1)
        drift = ((position + velocity).clamp(LOW, HIGH) - position) / self.scale
        walls = torch.cat(((position - LOW) / self.scale, (HIGH - position) / self.scale), -1)
        walls = walls.clamp(0, 3)
        near_wall = (1 - walls.amin(dim=-1, keepdim=True) / 3)
        features = torch.cat((norm, walls, parallel * near_wall), dim=-1)
        return rotation, drift, features

    def forward(self, z, tau, condition, step=0.0):
        rotation, drift, features = condition
        t = tau[:, None, None].expand(-1, NB, -1)
        if isinstance(step, torch.Tensor):
            d = step[:, None, None].expand_as(t)
        else:
            d = torch.full_like(t, step)
        relative = ((z - t * drift).unsqueeze(-2) @ rotation).squeeze(-2)
        clocks = torch.cat((t, t.square(), (1 - t + 0.01).log(), d), dim=-1)
        correction = self.net(torch.cat((relative, features, clocks), dim=-1))
        return drift + (rotation @ correction.unsqueeze(-1)).squeeze(-1)


def shortcut_target(model, z, tau, step, condition):
    """Express two stop-gradient half-steps as one x-prediction target."""
    with torch.no_grad():
        half = step / 2
        frac1 = (half / (1 - tau))[:, None, None]
        middle = z + frac1 * (model(z, tau, condition, half) - z)
        tau_middle = tau + half
        frac2 = (half / (1 - tau_middle))[:, None, None]
        end = middle + frac2 * (model(middle, tau_middle, condition, half) - middle)
        return z + ((1 - tau) / step)[:, None, None] * (end - z)


def train(seed, steps, shortcut=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    paths = sim(16000, TRAIN_FRAMES, rng)
    pairs = torch.from_numpy(np.diff(paths, axis=1))
    scale = pairs[:, 1:].std(dim=(0, 1), correction=0)
    assert torch.allclose((pairs[:, 1:] / scale).std(dim=(0, 1), correction=0), torch.ones(NB, 2))
    model = Flow(scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch = 384
    shortcut_count = batch // 4
    shortcut_rng = torch.Generator().manual_seed(seed + 4000)
    for i in range(steps):
        optimizer.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        rows = rng.integers(0, len(paths), batch)
        offsets = rng.integers(0, TRAIN_FRAMES - 2, batch)
        w = torch.from_numpy(windows(paths[rows], offsets, 3))
        target = (w[:, 2] - w[:, 1]) / scale
        tau = torch.rand(batch)
        tau[:batch // 2] = tau[:batch // 2].square()
        step = 0.0
        if shortcut:
            levels = torch.randint(2, 6, (shortcut_count,), generator=shortcut_rng)
            step = torch.full((batch,), 1 / 64)
            step[:shortcut_count] = 2.0 ** -levels
            grid = step[:shortcut_count]
            tau[:shortcut_count] = (tau[:shortcut_count] / grid).floor() * grid
        t = tau[:, None, None]
        z = (1 - t) * torch.randn_like(target) + t * target
        condition = model.condition(w[:, :2])
        prediction = model(z, tau, condition, step)
        if shortcut:
            rows = slice(shortcut_count)
            part = tuple(item[rows] for item in condition)
            target[rows] = shortcut_target(model, z[rows], tau[rows], step[rows], part)
        loss = (prediction - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def sample(model, context, noise, steps, shortcut=False):
    condition = model.condition(context)
    z = noise
    for i in range(steps):
        tau = z.new_full((len(z),), i / steps)
        endpoint = model(z, tau, condition, 1 / steps if shortcut else 0.0)
        z = z + (endpoint - z) / (steps - i)
    return z * model.scale


def oracle_trace(n, frames, rng):
    """Record the hidden speed and heading behind the unchanged simulator paths."""
    position = rng.uniform(0.15, 0.85, (n, NB, 2))
    angle = rng.uniform(0, 2 * np.pi, (n, NB))
    speed = rng.uniform(0.02, 0.05, (n, NB))
    positions = np.empty((n, frames, NB, 2), np.float32)
    drift = np.empty_like(positions)
    for t in range(frames):
        positions[:, t] = position
        drift[:, t] = np.stack((np.cos(angle), np.sin(angle)), -1) * speed[..., None]
        kick = rng.random((n, NB)) < Q
        angle = np.where(kick, rng.uniform(0, 2 * np.pi, (n, NB)), angle)
        position = position + np.stack((np.cos(angle), np.sin(angle)), -1) * speed[..., None]
        for ax in range(2):
            hit = (position[..., ax] < LOW) | (position[..., ax] > HIGH)
            position[..., ax] = position[..., ax].clip(LOW, HIGH)
            angle = np.where(hit, np.pi - angle if ax == 0 else -angle, angle)
    return positions, drift, speed


def turns(delta, previous):
    speed = np.linalg.norm(delta, axis=-1)
    previous_speed = np.linalg.norm(previous, axis=-1)
    return ((delta * previous).sum(axis=-1) < TURN_COS * speed * previous_speed) & (speed > 1e-7)


def oracle_moments(position, drift, speed, previous):
    angle = (np.arange(256) + 0.5) * (2 * np.pi / 256)
    directions = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    persistent = (position + drift).clip(LOW, HIGH) - position
    kicks = (position[..., None, :] + speed[..., None, None] * directions).clip(LOW, HIGH)
    kicks -= position[..., None, :]
    mean = (1 - Q) * persistent + Q * kicks.mean(axis=-2)
    second = (1 - Q) * (persistent ** 2).sum(-1) + Q * (kicks ** 2).sum(-1).mean(-1)
    speeds = (1 - Q) * np.linalg.norm(persistent, axis=-1) + Q * np.linalg.norm(kicks, axis=-1).mean(-1)
    turn_rates = (1 - Q) * turns(persistent, previous) + Q * turns(kicks, previous[..., None, :]).mean(-1)
    return mean, second, speeds, turn_rates


def known_answer():
    assert np.array_equal(oracle_trace(32, 40, np.random.default_rng(817))[0],
                          sim(32, 40, np.random.default_rng(817)))
    position = np.array([[0.5, 0.5]])
    motion = np.array([[0.03, 0.]])
    mean, second, speed, turn = oracle_moments(position, motion, np.array([0.03]), motion)
    np.testing.assert_allclose(speed, 0.03)
    np.testing.assert_allclose(second - (mean ** 2).sum(-1), 0.03 ** 2 * (1 - (1 - Q) ** 2))
    np.testing.assert_allclose(turn, Q * 5 / 6, atol=Q / 256)


@torch.inference_mode()
def gate1(model, seed):
    rng = np.random.default_rng(seed + 1000)
    cases, members = 8192, 32
    positions, drift, speed = oracle_trace(cases, TRAIN_FRAMES, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, cases)
    w = windows(positions, offsets, 3)
    previous = w[:, 1] - w[:, 0]
    valid = np.linalg.norm(previous, axis=-1) > 1e-7
    generator = torch.Generator().manual_seed(seed + 2000)
    context = torch.from_numpy(w[:, :2])
    draws = []
    for batch in context.split(128):
        flat = batch.repeat_interleave(members, 0)
        noise = torch.randn(len(flat), NB, 2, generator=generator)
        draws.append(sample(model, flat, noise, 64).reshape(len(batch), members, NB, 2))
    draws = torch.cat(draws).numpy()
    mean = draws.mean(axis=1, keepdims=True)
    spread = np.sqrt((((draws - mean) ** 2).sum(-1)).mean() * members / (members - 1))
    state = drift[np.arange(cases), offsets + 1]
    stats = [oracle_moments(w[s, 1], state[s], speed[s], previous[s])
             for s in (slice(i, i + 512) for i in range(0, cases, 512))]
    true_mean, second, true_speed, true_turn = map(np.concatenate, zip(*stats))
    conditional_variance = second - (true_mean ** 2).sum(-1)
    # Predicting the oracle mean with any function of context bounds its residual variance above.
    context_mean = observed_velocity(context).numpy() * (1 - Q)
    context_mean = (w[:, 1] + context_mean).clip(LOW, HIGH) - w[:, 1]
    lower = np.sqrt(conditional_variance.mean())
    upper = np.sqrt((conditional_variance + ((true_mean - context_mean) ** 2).sum(-1)).mean())
    sample_speed = np.linalg.norm(draws, axis=-1).mean()
    sample_turn = turns(draws, previous[:, None]).mean(axis=1)[valid].mean()
    true_speed, true_turn = true_speed.mean(), true_turn[valid].mean()
    passed = bool(abs(sample_speed / true_speed - 1) <= 0.03
                  and 1 / 1.5 <= sample_turn / true_turn <= 1.5 and spread > upper / 2)
    return dict(seed=seed, cases=cases, members=members, scale=model.scale.tolist(),
                speed=float(sample_speed), true_speed=float(true_speed),
                turn_fraction=float(sample_turn), true_turn_fraction=float(true_turn),
                spread=float(spread), true_spread_lower=float(lower), true_spread_upper=float(upper),
                observed_speed=float(np.linalg.norm(w[:, 2] - w[:, 1], axis=-1).mean()),
                observed_turn=float(turns(w[:, 2] - w[:, 1], previous)[valid].mean()),
                passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    known_answer()
    model = train(args.seed, args.steps)
    result = gate1(model, args.seed)
    print(json.dumps(result), flush=True)
    if result["passed"] and args.checkpoint:
        torch.save(dict(model=model.state_dict(), gate1=result, steps=args.steps), args.checkpoint)
