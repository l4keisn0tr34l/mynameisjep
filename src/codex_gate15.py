"""Brief 15: paired unclamped and clamp-trained learned-latent flow baselines."""

import argparse
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

import codex_gate12 as baseline
from codex_gate12 import (
    CASES, CUTOFF, D, GATE, HIGH, HORIZON, LOW, MEMBERS, NB, TRAIN_FRAMES,
    Flow, check_crps, clean_latents, crps, emit, generator, load_checkpoint,
    sim, windows,
)
from codex_gate13b import HORIZONS, inversion_grid, load_frozen_encoder, nearest
from codex_gate14 import decode


WIDTH = 8
UPDATES = 10000
PROBE_UPDATES = 8000
PREDECESSORS = tuple(h - 1 for h in HORIZONS)


def clamp(latent):
    return 3 * (latent / 3).tanh()


class ClampedFlow(Flow):
    def forward(self, noise, time_features, condition):
        return clamp(super().forward(noise, time_features, condition))

    def sample(self, context, noise, steps, clocks):
        return clamp(super().sample(context, noise, steps, clocks))


def checkpoint(arm, seed, width, updates):
    if arm == "v0" and seed in (2, 3):
        return baseline.CHECKPOINTS / f"gate12-flow-seed{seed}-w{width}-u{updates}.pt"
    return baseline.CHECKPOINTS / f"gate15-{arm}-seed{seed}-w{width}-u{updates}.pt"


def probe_passed(saved):
    gate = saved["gate"]
    return gate["passed"] and gate["rmse"] <= GATE and gate["probe_updates"] == PROBE_UPDATES


@torch.inference_mode()
def evaluate(args, device):
    started = monotonic()
    seed, arm = args.seed, args.arm
    saved = load_checkpoint(checkpoint(arm, seed, WIDTH, UPDATES))
    stored_arm = "flow" if arm == "v0" and seed in (2, 3) else arm
    assert (saved["arm"], saved["seed"], saved["width"], saved["updates"], saved["schedule"]) == (
        stored_arm, seed, WIDTH, UPDATES, UPDATES,
    )
    if not probe_passed(saved):
        raise SystemExit("Probe gate failed. Rollout skipped.")
    encoder = load_frozen_encoder(saved, device)
    model = (ClampedFlow() if arm == "v1" else Flow()).to(device).eval()
    model.load_state_dict(saved["flow"])

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.as_tensor(windows(paths, offsets, HORIZON + 2), device=device)
    clean, _ = clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, HORIZON + 2, D)
    bank_paths = sim(1000, TRAIN_FRAMES, np.random.default_rng(seed + 15000))
    bank, _ = clean_latents(encoder, bank_paths, device)
    grid_xy, grid_z = inversion_grid(encoder, device)

    measured = [h + 1 for h in HORIZONS]
    real_at_h = clean[:, measured]
    grid_rmse = (decode(real_at_h, grid_xy, grid_z) - truth[:, measured]).double().square().mean().sqrt()
    real_distances = nearest(real_at_h.reshape(-1, D), bank)[0].reshape(CASES, len(HORIZONS))
    reference = dict(zip(HORIZONS, real_distances.double().mean(dim=0).tolist()))
    truth_speed = (truth[:, measured] - truth[:, list(HORIZONS)]).norm(dim=-1)
    emit("reference", seed, arm=arm, grid_rmse=grid_rmse.item(), real_nn=reference,
         slow=(truth_speed < CUTOFF).sum(dim=(0, 2)).tolist(), balls=CASES * NB)

    initial_context = clean[:, :2].repeat_interleave(MEMBERS, dim=0)
    assert initial_context.shape == (CASES * MEMBERS, 2, D)
    for k in (3, 64):
        context = initial_context
        rng = generator(device, seed + 5000)
        clocks = model.clock(torch.arange(k, device=device) / k)
        for h in range(1, HORIZON + 1):
            noise = torch.randn((len(context), D), device=device, generator=rng)
            nxt = model.sample(context, noise, k, clocks)
            if arm == "v1":
                assert (nxt.abs() <= 3).all().item()
            context = torch.stack((context[:, -1], nxt), dim=1)
            if h in PREDECESSORS:
                previous_xy = decode(nxt, grid_xy, grid_z)
            if h not in HORIZONS:
                continue

            assert torch.isfinite(nxt).all().item()
            decoded = decode(nxt, grid_xy, grid_z)
            speed = (decoded - previous_xy).norm(dim=-1)
            outside = ((decoded < LOW) | (decoded > HIGH)).any(dim=-1)
            drift = nearest(nxt, bank)[0].double().mean().item()
            real = reference[h]
            metrics = {}
            if h == HORIZON:
                draws = decoded.reshape(CASES, MEMBERS, NB, 2).cpu()
                metrics["crps"] = crps(draws, truth[:, h + 1].cpu()).item()
            emit("rollout", seed, arm=arm, k=k, h=h, rollout_nn=drift, real_nn=real,
                 ratio=drift / real, gt3=int((nxt > 3).sum()),
                 abs_gt3=int((nxt.abs() > 3).sum()), components=nxt.numel(),
                 outside=int(outside.sum()), slow=int((speed < CUTOFF).sum()),
                 balls=speed.numel(), seconds=monotonic() - started, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "probe", "evaluate"))
    parser.add_argument("--seed", type=int, required=True, choices=(2, 3, 4, 5))
    parser.add_argument("--arm", required=True, choices=("v0", "v1"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.arm == "v0" and args.seed in (2, 3) and args.action != "evaluate":
        parser.error("V0 seeds 2 and 3 use the existing probed checkpoints")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.width = WIDTH
    args.updates = args.schedule = UPDATES
    args.probe_updates = PROBE_UPDATES
    args.resume = None

    if args.action == "train":
        flow_class = ClampedFlow if args.arm == "v1" else Flow
        with patch.object(baseline, "Flow", flow_class), patch.object(baseline, "checkpoint", checkpoint):
            baseline.train(args, device)
    elif args.action == "probe":
        with patch.object(baseline, "checkpoint", checkpoint):
            baseline.run_probe(args, device)
        saved = load_checkpoint(checkpoint(args.arm, args.seed, WIDTH, UPDATES))
        if not probe_passed(saved):
            raise SystemExit(2)
    else:
        check_crps()
        evaluate(args, device)


if __name__ == "__main__":
    main()
