"""Train and compare random switching and short self-rollout for the stochastic flow."""

import argparse
from time import monotonic

import numpy as np
import torch

from codex_gate5 import (
    CASES, CHECKPOINTS, MEMBERS, WALL_EPS, checkpoint, clearance, draws, emit,
    load_checkpoint, save_checkpoint,
)
from codex_gate6 import CUTOFF, SEEDS
from codex_gate7 import HORIZONS, MAX_SPEED
from codex_stoch import Flow, NB, TRAIN_FRAMES, sample, sim, windows
from codex_stoch_rollout import check_crps, crps


TRAIN_K = 3
BATCH = 384


def comparator_path(arm, seed):
    gate = 11 if arm == "S16" else 8
    return CHECKPOINTS / f"gate{gate}-{arm.lower()}-seed{seed}.pt"


def saved_model(arm, seed):
    path = checkpoint(seed) if arm == "flow" else comparator_path(arm, seed)
    saved = load_checkpoint(path)
    metadata = saved.get("gate1", saved)
    assert metadata["seed"] == seed
    if arm != "flow":
        assert saved["arm"] == arm
    return saved


@torch.no_grad()
def generate_context(model, prefix, depth, generator, steps=TRAIN_K):
    context = prefix
    for _ in range(depth):
        current = context[:, 1]
        noise = torch.randn(current.shape, generator=generator)
        position = current + sample(model, context, noise, steps)
        context = torch.stack((current, position), dim=1)
    return context


def train(arm, seed):
    started = monotonic()
    output = comparator_path(arm, seed)
    if output.exists():
        raise SystemExit(f"Checkpoint already exists: {output}")
    baseline = saved_model("flow", seed)
    updates = baseline["steps"]
    train_k = 16 if arm == "S16" else TRAIN_K
    torch.manual_seed(seed)
    data_rng = np.random.default_rng(seed)
    exposure_rng = np.random.default_rng(seed + 7000)
    rollout_rng = torch.Generator().manual_seed(seed + 8000)
    paths = sim(16000, TRAIN_FRAMES, data_rng)
    pairs = torch.from_numpy(np.diff(paths, axis=1))
    scale = pairs[:, 1:].std(dim=(0, 1), correction=0)
    torch.testing.assert_close(scale, baseline["model"]["scale"], rtol=0, atol=0)
    model = Flow(scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    depth_counts = [0] * 5
    for i in range(updates):
        optimizer.param_groups[0]["lr"] = 1e-3 * (1 - i / updates) + 1e-5
        rows = data_rng.integers(0, len(paths), BATCH)
        offsets = data_rng.integers(0, TRAIN_FRAMES - 2, BATCH)
        depth = 0
        if exposure_rng.random() < 0.5:
            depth = 1 if arm in ("S", "S16") else int(exposure_rng.integers(2, 5))
            early = offsets < depth
            offsets[early] = exposure_rng.integers(depth, TRAIN_FRAMES - 2, int(early.sum()))
        depth_counts[depth] += 1

        w = torch.from_numpy(windows(paths[rows], offsets - depth, depth + 3))
        context = generate_context(model, w[:, :2], depth, rollout_rng, train_k)
        target = (w[:, -1] - context[:, 1]) / scale
        tau = torch.rand(BATCH)
        tau[:BATCH // 2] = tau[:BATCH // 2].square()
        t = tau[:, None, None]
        z = (1 - t) * torch.randn_like(target) + t * target
        prediction = model(z, tau, model.condition(context))
        loss = (prediction - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (i + 1) % 2000 == 0 or i + 1 == updates:
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {arm}, seed {seed}, update {i + 1}")
            emit("train_progress", seed, arm=arm, update=i + 1, loss=loss.item(),
                 seconds=monotonic() - started)

    assert sum(depth_counts) == updates and not context.requires_grad
    saved = dict(model=model.state_dict(), arm=arm, seed=seed, steps=updates,
                 train_k=train_k, depth_counts=depth_counts)
    save_checkpoint(output, lambda file: torch.save(saved, file))
    emit("trained", seed, arm=arm, steps=updates, depth_counts=depth_counts,
         checkpoint=output.name, seconds=monotonic() - started)


def fraction_slow(speed):
    return (speed < CUTOFF).double().mean().item()


@torch.inference_mode()
def evaluate(arm, seed, k):
    started = monotonic()
    saved = saved_model(arm, seed)
    state = saved["model"]
    model = Flow(state["scale"])
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZONS[-1], rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, HORIZONS[-1] + 2))
    true_speed = truth.diff(dim=1).norm(dim=-1)
    incoming = true_speed[:, 0]
    interior = ((incoming >= CUTOFF) & (incoming <= MAX_SPEED)
                & (clearance(truth[:, 1]) > MAX_SPEED + WALL_EPS))
    true_inflow_n = int(interior.sum())
    true_inflow_slow = int((true_speed[:, 1][interior] < CUTOFF).sum())

    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    interior_members = interior.repeat_interleave(MEMBERS, dim=0)
    generator = torch.Generator().manual_seed(seed + 5000)
    tail, true_tail = {}, {}
    for h in range(1, HORIZONS[-1] + 1):
        current = context[:, 1]
        noise = torch.randn(current.shape, generator=generator)
        position = current + draws(model, context, noise, k)
        speed = (position - current).norm(dim=-1)
        if h == 1:
            inflow_n = int(interior_members.sum())
            inflow_slow = int((speed[interior_members] < CUTOFF).sum())
        if h in HORIZONS:
            tail[h] = fraction_slow(speed)
            true_tail[h] = fraction_slow(true_speed[:, h])
        context = torch.stack((current, position), dim=1)

    assert inflow_n == MEMBERS * true_inflow_n and inflow_n > 0
    ensemble = position.reshape(CASES, MEMBERS, NB, 2)
    mean_speed = speed.double().mean().item()
    true_mean_speed = true_speed[:, -1].double().mean().item()
    emit("evaluated", seed, arm=arm, k=k, tail=tail, true_tail=true_tail,
         speed=mean_speed, true_speed=true_mean_speed,
         deficit_pct=100 * (1 - mean_speed / true_mean_speed),
         crps=crps(ensemble, truth[:, -1]).item(), inflow=inflow_slow / inflow_n,
         inflow_slow=inflow_slow, inflow_n=inflow_n, true_inflow_slow=true_inflow_slow,
         true_inflow_n=true_inflow_n, seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", choices=("S", "R", "S16"))
    action.add_argument("--evaluate", choices=("flow", "S", "R", "S16"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--k", type=int, choices=(3, 64))
    args = parser.parse_args()
    if (args.evaluate is None) != (args.k is None):
        parser.error("--k is required with --evaluate and only valid with --evaluate")
    torch.set_num_threads(1)
    if args.train:
        train(args.train, args.seed)
    else:
        check_crps()
        evaluate(args.evaluate, args.seed, args.k)


if __name__ == "__main__":
    main()
