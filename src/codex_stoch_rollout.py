"""Gate 2 speed and coordinate CRPS for validated stochastic flow models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from codex_stoch import Flow, NB, TRAIN_FRAMES, gate1, known_answer, sample, sim, train, windows


STEPS = (1, 2, 4, 8, 16, 64)
HORIZONS = (1, 16, 24)
CASES, MEMBERS = 1024, 16


def crps(samples, truth):
    ordered = samples.sort(dim=1).values
    count = samples.shape[1]
    ranks = 2 * torch.arange(count, dtype=samples.dtype) - count + 1
    spread_term = (ordered * ranks[None, :, None, None]).sum(dim=1) / count ** 2
    return ((samples - truth[:, None]).abs().mean(dim=1) - spread_term).mean()


def check_crps():
    draws = torch.tensor([[[[0.0]], [[2.0]]]])
    truth = torch.tensor([[[1.0]]])
    assert crps(draws, truth).item() == 0.5
    assert crps(draws[:, :1], truth).item() == 1.0
    rng = torch.Generator().manual_seed(817)
    draws = torch.randn(5, 7, NB, 2, generator=rng)
    truth = torch.randn(5, NB, 2, generator=rng)
    pairwise = (draws[:, :, None] - draws[:, None, :]).abs().mean()
    torch.testing.assert_close(crps(draws, truth), (draws - truth[:, None]).abs().mean() - pairwise / 2)


@torch.inference_mode()
def rollout(model, truth, seed, steps, shortcut=False):
    generator = torch.Generator().manual_seed(seed + 5000)
    n = len(truth)
    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    result = {}
    for h in range(1, HORIZONS[-1] + 1):
        noise = torch.randn(n * MEMBERS, NB, 2, generator=generator)
        delta = torch.cat([sample(model, c, z, steps, shortcut)
                           for c, z in zip(context.split(2048), noise.split(2048))])
        previous = context[:, 1]
        position = previous + delta
        context = torch.stack((previous, position), dim=1)
        if h in HORIZONS:
            ensemble = position.reshape(n, MEMBERS, NB, 2)
            speed = (position - previous).norm(dim=-1).mean().item()
            true_speed = (truth[:, h + 1] - truth[:, h]).norm(dim=-1).mean().item()
            result[h] = dict(speed=speed, true_speed=true_speed, deficit_pct=100 * (1 - speed / true_speed),
                             crps=crps(ensemble, truth[:, h + 1]).item())
    return result


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--validated", type=Path, required=True)
    args = parser.parse_args()
    seed = args.seed
    torch.set_num_threads(1)
    known_answer()
    check_crps()

    checkpoint = torch.load(args.validated, map_location="cpu", weights_only=True)
    if not checkpoint["gate1"]["passed"] or checkpoint["gate1"]["seed"] != 1:
        raise SystemExit("A passing seed-1 Gate 1 checkpoint is required.")
    updates = checkpoint["steps"]
    if seed == 1:
        model = Flow(checkpoint["model"]["scale"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        validation = checkpoint["gate1"]
    else:
        model = train(seed, updates)
        validation = gate1(model, seed)
    emit(stage="validation", **validation)
    if not validation["passed"]:
        raise SystemExit(f"Gate 1 failed for seed {seed}. Rollouts are gated on validation.")

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZONS[-1], rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, HORIZONS[-1] + 2))
    for steps in STEPS:
        emit(stage="rollout", seed=seed, model="flow", steps=steps, metrics=rollout(model, truth, seed, steps))
    shortcut = train(seed, updates, shortcut=True)
    emit(stage="rollout", seed=seed, model="shortcut", steps=4, metrics=rollout(shortcut, truth, seed, 4, True))


if __name__ == "__main__":
    main()
