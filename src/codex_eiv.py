"""Target-noise and replica tests on the ctxlen.py bouncing-ball testbed."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ctxlen import PredL
from testbed import D, NB, R, Enc, render, sim, varreg


L = 2
HORIZONS = (1, 4, 8, 16, 32)
BATCH_SIZE = 128
PIXEL_SIGMA = 0.02


def augment(frames, rng):
    """Shift each frame by independent x/y offsets with zero padding."""
    offsets = torch.randint(-1, 2, (len(frames), 2, 1, 1), generator=rng)
    grid = torch.arange(1, R + 1)
    rows = grid[None, :, None] - offsets[:, 0]
    cols = grid[None, None, :] - offsets[:, 1]
    padded = F.pad(frames, (1, 1, 1, 1)).permute(0, 2, 3, 1)
    shifted = padded[torch.arange(len(frames))[:, None, None], rows, cols].permute(0, 3, 1, 2)
    return shifted + PIXEL_SIGMA * torch.randn(shifted.shape, generator=rng)


@torch.no_grad()
def replicas(encoder, frames, rng):
    return encoder(augment(frames, rng)), encoder(augment(frames, rng))


def train(mode, sigma, seed, steps, progress):
    torch.manual_seed(seed)
    data_rng = np.random.default_rng(seed)
    aug_rng = torch.Generator().manual_seed(seed + 2000)
    noise1_rng = torch.Generator().manual_seed(seed + 3000)
    noise2_rng = torch.Generator().manual_seed(seed + 4000)
    encoder, predictor = Enc(), PredL(L)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3, weight_decay=1e-4
    )
    length = 48
    for step in range(1, steps + 1):
        positions = sim(BATCH_SIZE, length, data_rng)
        starts = data_rng.integers(0, length - L, BATCH_SIZE)
        frames = torch.from_numpy(render(positions[np.arange(BATCH_SIZE)[:, None], starts[:, None] + np.arange(L + 1)]))
        latents = encoder(frames)
        target = latents[:, L].detach()
        if mode != "controlled":
            target, other = replicas(encoder, frames[:, L], aug_rng)
        if sigma:
            target = target + sigma * torch.randn(target.shape, generator=noise1_rng)
        if mode == "replica-mean":
            if sigma:
                other = other + sigma * torch.randn(other.shape, generator=noise2_rng)
            target = (target + other) / 2

        loss = F.mse_loss(predictor(latents[:, :L]), target) + varreg(latents)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 250 == 0 or step == steps:
            progress(stage="train", train_steps=step, train_loss=float(loss.detach()))
    return encoder, predictor


def fit_probe(encoder, rng, progress):
    with torch.no_grad():
        positions = sim(300, 40, rng)
        latents = encoder(torch.from_numpy(render(positions))).reshape(-1, D)
        labels = torch.from_numpy(positions).reshape(-1, NB * 2)

    probe = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, NB * 2))
    optimizer = torch.optim.Adam(probe.parameters(), 3e-3)
    for step in range(5000):
        optimizer.param_groups[0]["lr"] = 3e-3 * (1 - step / 5000) + 1e-5
        indices = torch.randint(0, len(latents), (512,))
        loss = F.mse_loss(probe(latents[indices]), labels[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 1000 == 0:
            progress(stage="probe", probe_steps=step + 1, probe_loss=float(loss.detach()))
    return probe


def replica_covariance(diff):
    centered = diff - diff.mean(0)
    return centered.T @ centered / (2 * (len(diff) - 1))


@torch.no_grad()
def calibrate(encoder, frames, clean, sigma, seed):
    aug_rng = torch.Generator().manual_seed(seed + 5000)
    noise_rng = torch.Generator().manual_seed(seed + 6000)
    first, second = replicas(encoder, frames.flatten(0, 1), aug_rng)
    augment_cov = replica_covariance(first - second)
    first = first + sigma * torch.randn(first.shape, generator=noise_rng)
    second = second + sigma * torch.randn(second.shape, generator=noise_rng)
    noisy_cov = replica_covariance(first - second)
    clean = clean.reshape(-1, D)
    mean_error = (first + second) / 2 - clean
    return {
        "frames": len(first),
        "augmentation_covariance": augment_cov.tolist(),
        "noisy_target_covariance": noisy_cov.tolist(),
        "augmentation_sd": float(augment_cov.diag().mean().sqrt()),
        "single_target_sd": float(noisy_cov.diag().mean().sqrt()),
        "replica_mean_sd": float((noisy_cov.diag().mean() / 2).sqrt()),
        "single_target_rms_to_clean": float(((first - clean).square().mean() + (second - clean).square().mean()).div(2).sqrt()),
        "replica_mean_rms_to_clean": float(mean_error.square().mean().sqrt()),
    }


@torch.no_grad()
def evaluate(encoder, predictor, probe, rng, mode, sigma, seed):
    horizon = HORIZONS[-1]
    positions = sim(256, horizon + L, rng)
    frames = torch.from_numpy(render(positions))
    latents = encoder(frames)
    labels = torch.from_numpy(positions).flatten(2)

    def position_rmse(z, y):
        return float((probe(z) - y).square().mean().sqrt())

    floor = position_rmse(latents, labels)
    teacher_forced = np.mean([
        position_rmse(predictor(latents[:, t - L:t]), labels[:, t])
        for t in range(L, horizon + L)
    ])
    context = latents[:, :L]
    free = {}
    for step in range(1, horizon + 1):
        predicted = predictor(context)
        context = torch.cat((context[:, 1:], predicted[:, None]), dim=1)
        if step in HORIZONS:
            free[step] = position_rmse(predicted, labels[:, L - 1 + step])

    metrics = {
        "probe_real": floor,
        "tf": float(teacher_forced),
        "free": free,
        "h8_over_probe_floor": free[8] / floor,
        "position_step_rms": float(labels.diff(dim=1).square().mean().sqrt()),
        "latent_step_rms": float(latents.diff(dim=1).square().mean().sqrt()),
    }
    if mode != "controlled":
        metrics["replicas"] = calibrate(encoder, frames, latents, sigma, seed)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled", "replica-single", "replica-mean"), required=True)
    parser.add_argument("--sigma", type=float, choices=(0., .1, .2, .4), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(1)
    start = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"EIV_{args.mode}_s{args.sigma:.1f}_seed{args.seed}.json"
    staging = output.with_suffix(f".tmp.{os.getpid()}")
    result = dict(L=L, mode=args.mode, sigma=args.sigma, seed=args.seed, steps=args.steps,
                  batch_size=BATCH_SIZE, device="cpu", torch_threads=torch.get_num_threads(),
                  omp_num_threads=os.environ.get("OMP_NUM_THREADS"), torch_version=str(torch.__version__),
                  numpy_version=np.__version__, status="running", stage="train", train_steps=0)

    def progress(**updates):
        result.update(updates, secs=time.monotonic() - start)
        staging.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        staging.replace(output)

    progress()
    encoder, predictor = train(args.mode, args.sigma, args.seed, args.steps, progress)
    rng = np.random.default_rng(args.seed + 1000)
    probe = fit_probe(encoder, rng, progress)
    progress(stage="evaluate")
    metrics = evaluate(encoder, predictor, probe, rng, args.mode, args.sigma, args.seed)
    progress(stage="complete", status="complete", **metrics)


if __name__ == "__main__":
    main()
