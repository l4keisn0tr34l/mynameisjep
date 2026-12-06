"""Brief 14 inference-only comparison of latent feedback rules."""

import argparse
from time import monotonic

import numpy as np
import torch

from codex_gate12 import (
    CASES, CUTOFF, D, HIGH, HORIZON, LOW, MEMBERS, NB, TRAIN_FRAMES, Flow,
    check_crps, clean_latents, crps, emit, generator, load_checkpoint, sim, windows,
)
from codex_gate13b import (
    HORIZONS, UPDATES, assert_frozen, fine_checkpoint, inversion_grid,
    load_baseline, load_frozen_encoder, nearest,
)


ARMS = ('as-is', 'clamp', 'oracle')
SPEED_PREDECESSORS = tuple(h - 1 for h in HORIZONS)


def decode(latents, grid_xy, grid_z):
    matches = nearest(latents.reshape(-1, D // NB), grid_z)[1]
    return grid_xy[matches].reshape(*latents.shape[:-1], NB, 2)


@torch.inference_mode()
def evaluate(seed, weights, device):
    started = monotonic()
    base = load_baseline(seed)
    saved = base
    if weights == 'fl':
        saved = load_checkpoint(fine_checkpoint(weights, seed))
        assert (saved['seed'], saved['arm'], saved['updates']) == (seed, weights, UPDATES)
        assert_frozen(saved, base)
    encoder = load_frozen_encoder(base, device)
    model = Flow().to(device).eval().requires_grad_(False)
    model.load_state_dict(saved['flow'])

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.as_tensor(windows(paths, offsets, HORIZON + 2), device=device)
    clean, _ = clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, HORIZON + 2, D)
    real_paths = sim(1000, TRAIN_FRAMES, np.random.default_rng(seed + 15000))
    real_bank, _ = clean_latents(encoder, real_paths, device)
    grid_xy, grid_z = inversion_grid(encoder, device)
    measured = [h + 1 for h in HORIZONS]
    clean_at_h = clean[:, measured]
    clean_decoded = decode(clean_at_h, grid_xy, grid_z)
    grid_rmse = (clean_decoded - truth[:, measured]).double().square().mean().sqrt().item()
    assert grid_rmse < 0.001
    real_distances = nearest(clean_at_h.reshape(-1, D), real_bank)[0]
    reference = real_distances.reshape(CASES, len(HORIZONS)).double().mean(dim=0).tolist()
    truth_speed = (truth[:, measured] - truth[:, list(HORIZONS)]).norm(dim=-1)
    emit('reference', seed, weights=weights, grid_rmse=grid_rmse, real_nn=reference,
         speed=truth_speed.double().mean(dim=(0, 2)).tolist(),
         slow=(truth_speed < CUTOFF).sum(dim=(0, 2)).tolist(), balls=CASES * NB)

    initial_context = clean[:, :2].repeat_interleave(MEMBERS, dim=0)
    assert initial_context.shape == (CASES * MEMBERS, 2, D)
    for k in (3, 64):
        clocks = model.clock(torch.arange(k, device=device) / k)
        for arm in ARMS:
            context = initial_context
            rng = generator(device, seed + 5000)
            for h in range(1, HORIZON + 1):
                noise = torch.randn((len(context), D), device=device, generator=rng)
                nxt = model.sample(context, noise, k, clocks)
                if arm == 'clamp':
                    nxt = 3 * (nxt / 3).tanh()
                elif arm == 'oracle':
                    assigned = decode(nxt, grid_xy, grid_z)
                    nxt, _ = clean_latents(encoder, assigned, device)
                context = torch.stack((context[:, -1], nxt), dim=1)

                if h in SPEED_PREDECESSORS:
                    previous_xy = decode(nxt, grid_xy, grid_z)
                if h not in HORIZONS:
                    continue

                assert torch.isfinite(nxt).all().item()
                if arm != 'as-is':
                    assert (nxt.abs() <= 3).all().item()
                decoded = decode(nxt, grid_xy, grid_z)
                speed = (decoded - previous_xy).norm(dim=-1)
                outside = ((decoded < LOW) | (decoded > HIGH)).any(dim=-1)
                real = reference[HORIZONS.index(h)]
                drift = nearest(nxt, real_bank)[0].double().mean().item()
                metrics = {}
                if h == HORIZON:
                    draws = decoded.reshape(CASES, MEMBERS, NB, 2).cpu()
                    metrics['crps'] = crps(draws, truth[:, h + 1].cpu()).item()
                emit('rollout', seed, weights=weights, k=k, arm=arm, h=h,
                     rollout_nn=drift, real_nn=real, ratio=drift / real,
                     speed=speed.double().mean().item(), slow=int((speed < CUTOFF).sum()),
                     outside=int(outside.sum()), balls=outside.numel(),
                     gt3=int((nxt > 3).sum()), abs_gt3=int((nxt.abs() > 3).sum()),
                     components=nxt.numel(), seconds=monotonic() - started, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(2, 3))
    parser.add_argument('--weights', required=True, choices=('baseline', 'fl'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    check_crps()
    evaluate(args.seed, args.weights, device)


if __name__ == '__main__':
    main()
