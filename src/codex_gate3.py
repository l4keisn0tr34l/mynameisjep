"""CPU posterior-mean oracle for the wall-free Gate 2 Euler sampler."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from codex_stoch import Flow, HIGH, LOW, NB, Q, TRAIN_FRAMES, sample, sim, windows
from codex_stoch_rollout import CASES, HORIZONS, MEMBERS, STEPS


@lru_cache(maxsize=None)
def circle(count):
    angles = torch.arange(count, dtype=torch.float64) * (2 * torch.pi / count)
    directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
    return directions, directions[:, 0].square()


class InteriorOracle:
    def __init__(self, scale, quadrature_factor):
        self.scale = scale
        self.quadrature_factor = quadrature_factor

    def condition(self, velocity):
        radius = velocity.norm(dim=-1, keepdim=True)
        direction = velocity / radius
        return velocity / self.scale, radius / self.scale, direction

    def __call__(self, z, tau, condition, _step):
        drift, scaled_radius, heading = condition
        t = tau[0].item()  # sample() gives every row the same Euler time.
        if t == 0:
            return (1 - Q) * drift

        # The Gaussian log likelihood on the scaled circle, up to a common constant.
        radius_over_noise = (t / (1 - t)) * scaled_radius
        linear = z * radius_over_noise / (1 - t)
        squared = radius_over_noise.square()
        quadratic_x = (squared[:, 1:] - squared[:, :1]) / 2
        count = self.quadrature_factor * max(32, int(16 / (1 - t)))
        directions, cos_squared = circle(count)
        log_kick = linear @ directions.T + quadratic_x * cos_squared
        log_drift = (linear * heading).sum(-1, keepdim=True) + quadratic_x * heading[:, :1].square()
        peak = torch.maximum(log_drift, log_kick.amax(dim=-1, keepdim=True))
        kick_weight = (Q / count) * (log_kick - peak).exp()
        drift_weight = (1 - Q) * (log_drift - peak).exp()
        kick_mean = (kick_weight @ directions) * scaled_radius
        return (drift_weight * drift + kick_mean) / (drift_weight + kick_weight.sum(-1, keepdim=True))


def known_answer():
    scale = torch.tensor([[0.025, 0.025], [0.024, 0.026]], dtype=torch.float64)
    velocity = torch.tensor([[0.03, 0.04], [-0.04, 0.03]], dtype=torch.float64)
    z = torch.tensor([[-1.0, 1.0], [0.04 / 0.024, -0.03 / 0.026]], dtype=torch.float64)
    model = InteriorOracle(scale, 1)
    torch.testing.assert_close(sample(model, velocity, z, 1), (1 - Q) * velocity)

    # Integrate the original Gaussian residual independently at a fine angular resolution.
    directions, _ = circle(16384)
    targets = (velocity.norm(dim=-1)[:, None, None] * directions) / scale[:, None]
    for t in (0.5, 0.875, 63 / 64):
        drift = velocity / scale
        kick_log = -0.5 * ((z[:, None] - t * targets) / (1 - t)).square().sum(-1)
        drift_log = -0.5 * ((z - t * drift) / (1 - t)).square().sum(-1, keepdim=True)
        weights = torch.cat((kick_log + np.log(Q / len(directions)), drift_log + np.log(1 - Q)), dim=1)
        expected = (weights.softmax(dim=1).unsqueeze(-1) * torch.cat((targets, drift[:, None]), dim=1)).sum(1)
        actual = model(z, z.new_full((len(z),), t), model.condition(velocity), 0)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


def deficit(speeds, reference):
    return 100 * (1 - speeds.mean().item() / reference)


def evaluate(seed, quadrature_factor, checkpoint):
    # Reproduce the training normalization without training any model.
    paths = sim(16000, TRAIN_FRAMES, np.random.default_rng(seed))
    deltas = torch.from_numpy(np.diff(paths, axis=1))
    scale = deltas[:, 1:].std(dim=(0, 1), correction=0)

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZONS[-1], rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, 3))
    position = truth[:, 1].double()
    velocity = position - truth[:, 0].double()
    radius = velocity.norm(dim=-1)
    clearance = torch.minimum(position - LOW, HIGH - position).amin(dim=-1)
    # A wall hit in the preceding step would end on a wall, outside this mask.
    interior = (clearance > radius + 1e-6) & (radius > 0)
    reference = radius[interior].mean().item()
    realized = (truth[:, 2].double() - position).norm(dim=-1)
    torch.testing.assert_close(realized[interior], radius[interior], rtol=0, atol=1e-7)

    generator = torch.Generator().manual_seed(seed + 5000)
    noise = torch.randn(CASES, MEMBERS, NB, 2, generator=generator)
    oracle_noise = noise.transpose(1, 2)[interior].flatten(0, 1).double()
    oracle_velocity = velocity[interior].repeat_interleave(MEMBERS, dim=0)
    oracle_scale = scale.expand(CASES, -1, -1)[interior].repeat_interleave(MEMBERS, dim=0).double()
    batches = list(zip(oracle_velocity.split(1024), oracle_scale.split(1024), oracle_noise.split(1024)))

    learned = None
    if seed == 1 and checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        torch.testing.assert_close(scale, state["scale"], rtol=0, atol=0)
        learned = Flow(scale).eval()
        learned.load_state_dict(state)
        histories = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
        previous = histories[:, 1]
        contexts = histories.split(2048)
        learned_noise = noise.flatten(0, 1).split(2048)

    print(json.dumps(dict(seed=seed, scale=scale.tolist(), interior_balls=int(interior.sum()),
                          total_balls=interior.numel(), reference_speed=reference)), flush=True)
    for steps in STEPS:
        draws = torch.cat([sample(InteriorOracle(s, quadrature_factor), v, z, steps) for v, s, z in batches])
        speed = draws.norm(dim=-1).reshape(-1, MEMBERS)
        mc_se = 100 / reference * (speed.var(dim=1).sum().item() / MEMBERS) ** 0.5 / len(speed)
        result = dict(seed=seed, steps=steps, oracle_deficit_pct=deficit(speed, reference), mc_se_pp=mc_se)
        if learned is not None:
            draws = torch.cat([sample(learned, c, z, steps) for c, z in zip(contexts, learned_noise)])
            speed = ((previous + draws) - previous).norm(dim=-1)
            interior_speed = speed.reshape(CASES, MEMBERS, NB).transpose(1, 2)[interior]
            result["learned_interior_deficit_pct"] = deficit(interior_speed, reference)
            realized_reference = (truth[:, 2] - truth[:, 1]).norm(dim=-1).mean().item()
            result["learned_all_deficit_pct"] = deficit(speed, realized_reference)
        print(json.dumps(result, allow_nan=False), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="optional Gate 2 seed-1 checkpoint")
    parser.add_argument("--quadrature-factor", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    known_answer()
    for seed in (1, 2, 3):
        evaluate(seed, args.quadrature_factor, args.checkpoint)


if __name__ == "__main__":
    main()
