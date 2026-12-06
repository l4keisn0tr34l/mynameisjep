"""Brief 17: four-frame learned latent flow with paired batch-level switching."""

import argparse
import signal
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import codex_gate12 as baseline
from codex_gate12 import (
    BATCH, CASES, CHECKPOINTS, D, DELTA_SCALE, HORIZON, MEMBERS, NB, TRAIN_FRAMES, TRAIN_K,
    Encoder, clean_latents, emit, generator, load_checkpoint, save_checkpoint, sim, varreg, windows,
)
from codex_gate13b import load_frozen_encoder, nearest
from codex_gate15 import PROBE_UPDATES, UPDATES, WIDTH, ClampedFlow, probe_passed
from codex_gate16 import (
    BALL_DIM, GEOMETRY_STEPS, HORIZONS, check_metrics, energy_score, normal_fraction,
    simulator_step, tangent_basis,
)

CONTEXT = 4
WINDOW = CONTEXT + 2
ARMS = ("f0", "f1")
SEEDS = (2, 3, 4, 5)


class FourFrameFlow(ClampedFlow):
    def __init__(self):
        super().__init__()
        self.context = nn.Linear((CONTEXT + 1) * D, self.context.out_features)

    def condition(self, context):
        delta = DELTA_SCALE * (context[:, -1] - context[:, -2])
        return self.context(torch.cat((context.flatten(start_dim=1), delta), dim=-1))


def shift(context, next_frame):
    return torch.cat((context[:, 1:], next_frame[:, None]), dim=1)


def training_context(model, latents, replace, sample_rng, clocks):
    if not replace:
        return latents[:, 1:CONTEXT + 1]
    with torch.no_grad():
        noise = torch.randn(
            (len(latents), D), device=latents.device, generator=sample_rng)
        latest = model.sample(latents[:, :CONTEXT], noise, TRAIN_K, clocks)
    return shift(latents[:, :CONTEXT], latest)


def checkpoint(arm, seed, width=WIDTH, updates=UPDATES):
    return CHECKPOINTS / f"gate17-{arm}-seed{seed}-w{width}-u{updates}.pt"


def train(args, device):
    started = monotonic()
    output = checkpoint(args.arm, args.seed)
    partial = output.with_suffix(".partial.pt")
    if output.exists():
        raise FileExistsError(output)

    stopping = False

    def stop_after_update(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_after_update)
    signal.signal(signal.SIGINT, stop_after_update)
    torch.manual_seed(args.seed)
    encoder = Encoder(WIDTH).to(device)
    model = FourFrameFlow().to(device)
    optimizer = torch.optim.AdamW(
        [{"params": encoder.parameters()}, {"params": model.parameters()}],
        lr=1e-3, fused=device.type == "cuda",
    )
    paths = sim(16000, TRAIN_FRAMES, np.random.default_rng(args.seed))
    randomness = {
        "data": np.random.default_rng(args.seed + 6000),
        "switch": np.random.default_rng(args.seed + 7000),
        "sample": generator(device, args.seed + 8000),
        "flow": generator(device, args.seed + 9000),
    }
    args.resume = partial if partial.exists() else None
    start, switched = baseline.resume_or_new(args, encoder, model, optimizer, randomness)
    assert 0 <= start < UPDATES
    clocks = model.clock(torch.arange(TRAIN_K, device=device) / TRAIN_K)
    for i in range(start, UPDATES):
        flow_lr = 1e-5 + 1e-3 * (1 - i / UPDATES)
        optimizer.param_groups[0]["lr"] = 0.3 * flow_lr
        optimizer.param_groups[1]["lr"] = flow_lr
        rows = randomness["data"].integers(0, len(paths), BATCH)
        offsets = randomness["data"].integers(0, TRAIN_FRAMES - WINDOW + 1, BATCH)
        frames = torch.as_tensor(windows(paths[rows], offsets, WINDOW), device=device)
        replace = args.arm == "f1" and randomness["switch"].random() < 0.5

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            latents = encoder.encode(frames)
        regularizer = varreg(latents)
        context = training_context(model, latents, replace, randomness["sample"], clocks)
        switched += int(replace)
        target = DELTA_SCALE * (latents[:, -1] - context[:, -1]).detach()

        rng = randomness["flow"]
        tau = torch.rand(BATCH, device=device, generator=rng)
        tau[:BATCH // 2] = tau[:BATCH // 2].square()
        noise = torch.randn(target.shape, device=device, generator=rng)
        interpolated = torch.lerp(noise, target, tau[:, None])
        prediction = model(interpolated, model.clock(tau), model.condition(context))
        flow_loss = ((prediction - target).square() * (0.1 + 0.9 * tau[:, None])).mean()
        loss = flow_loss + regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        updates = i + 1
        if stopping or updates % 500 == 0 or updates == UPDATES:
            assert torch.isfinite(loss)
            saved = dict(seed=args.seed, arm=args.arm, width=WIDTH, updates=updates,
                         switched=switched, encoder=encoder.state_dict(), flow=model.state_dict(),
                         optimizer=optimizer.state_dict(), schedule=UPDATES,
                         randomness={
                             name: rng.bit_generator.state if isinstance(rng, np.random.Generator)
                             else rng.get_state() for name, rng in randomness.items()
                         })
            save_checkpoint(output if updates == UPDATES else partial,
                            lambda file: torch.save(saved, file))
            emit("train_progress", args.seed, arm=args.arm, updates=updates, switched=switched,
                 flow=flow_loss.item(), varreg=regularizer.item(), seconds=monotonic() - started)
            if stopping and updates < UPDATES:
                raise SystemExit(124)

    partial.unlink(missing_ok=True)
    emit("trained", args.seed, arm=args.arm, checkpoint=output.name,
         switched=switched, seconds=monotonic() - started)


def probe(args, device):
    with patch.object(baseline, "checkpoint", checkpoint):
        baseline.run_probe(args, device)
    if not probe_passed(load_checkpoint(checkpoint(args.arm, args.seed))):
        raise SystemExit(2)


def evaluation_data(seed):
    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - CONTEXT, CASES)
    truth = windows(paths, offsets, HORIZON + CONTEXT)

    # Reconstruct the simulator state at the last of the four observed frames.
    rng = np.random.default_rng(seed + 3000)
    position = rng.uniform(0.15, 0.85, (CASES, NB, 2))
    angle = rng.uniform(0, 2 * np.pi, (CASES, NB))
    speed = rng.uniform(0.02, 0.05, (CASES, NB))
    initial_position = np.empty_like(position)
    initial_angle = np.empty_like(angle)
    origins = offsets + CONTEXT - 1
    for t, frame in enumerate(paths.swapaxes(0, 1)):
        np.testing.assert_array_equal(position.astype(np.float32), frame)
        selected = origins == t
        initial_position[selected] = position[selected]
        initial_angle[selected] = angle[selected]
        position, angle = simulator_step(position, angle, speed, rng)
    np.testing.assert_array_equal(initial_position.astype(np.float32), truth[:, CONTEXT - 1])

    position = np.repeat(initial_position[:, None], MEMBERS, axis=1)
    angle = np.repeat(initial_angle[:, None], MEMBERS, axis=1)
    oracle_rng = np.random.default_rng(seed + 14000)
    clim_rng = np.random.default_rng(seed + 24000)
    cases = np.arange(CASES)[:, None]
    climatology, perfect = {}, {}
    for h in range(1, HORIZON + 1):
        position, angle = simulator_step(position, angle, speed[:, None], oracle_rng)
        if h in HORIZONS:
            perfect[h] = position.astype(np.float32)
            donors = clim_rng.integers(0, CASES - 1, size=(CASES, MEMBERS))
            donors += donors >= cases
            assert (donors != cases).all()
            climatology[h] = truth[donors, CONTEXT - 1 + h]
    return truth, climatology, perfect


@torch.no_grad()
def evaluate(args, device):
    started = monotonic()
    seed, arm = args.seed, args.arm
    saved = load_checkpoint(checkpoint(arm, seed))
    assert (saved["arm"], saved["seed"], saved["width"], saved["updates"], saved["schedule"]) == (
        arm, seed, WIDTH, UPDATES, UPDATES,
    )
    if "gate" not in saved or not probe_passed(saved):
        raise SystemExit("Passing probe required. Rollout skipped.")
    encoder = load_frozen_encoder(saved, device)
    model = FourFrameFlow().to(device).eval()
    model.load_state_dict(saved["flow"])

    truth, climatology, perfect = evaluation_data(seed)
    truth = torch.from_numpy(truth)
    clean, _ = clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, HORIZON + CONTEXT, D)
    clean_balls = clean.reshape(CASES, HORIZON + CONTEXT, NB, BALL_DIM)
    bank_paths = sim(1000, TRAIN_FRAMES, np.random.default_rng(seed + 15000))
    bank, _ = clean_latents(encoder, bank_paths, device)

    target_indices = [CONTEXT - 1 + h for h in HORIZONS]
    real_nn = nearest(clean[:, target_indices].reshape(-1, D), bank)[0].reshape(CASES, len(HORIZONS))
    real_nn = dict(zip(HORIZONS, real_nn.double().mean(dim=0).tolist()))
    reference = {}
    for h, target_index in zip(HORIZONS, target_indices):
        scores = {}
        for name, draws in (("climatology", climatology[h]), ("perfect", perfect[h])):
            latents, _ = clean_latents(encoder, draws, device)
            scores[name] = energy_score(latents.reshape(CASES, MEMBERS, NB, BALL_DIM),
                                        clean_balls[:, target_index])
        reference[h] = scores
        emit("reference", seed, arm=arm, h=h, real_nn=real_nn[h],
             climatology_es=scores["climatology"], perfect_es=scores["perfect"])

    predecessors = [CONTEXT - 2 + h for h in GEOMETRY_STEPS]
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        positions = truth[:, predecessors].to(device)
        bases = dict(zip(GEOMETRY_STEPS, tangent_basis(encoder, positions).unbind(dim=1)))
    finally:
        torch.set_float32_matmul_precision(precision)
    for h, predecessor in zip(GEOMETRY_STEPS, predecessors):
        delta = clean_balls[:, predecessor + 1] - clean_balls[:, predecessor]
        normal, zeros = normal_fraction(delta, bases[h])
        emit("true_geometry", seed, arm=arm, h=h, normal=normal, tangent=1 - normal, zeros=zeros)

    initial = clean[:, :CONTEXT].repeat_interleave(MEMBERS, dim=0)
    assert initial.shape == (CASES * MEMBERS, CONTEXT, D)
    for k in (3, 64):
        rng = generator(device, seed + 5000)
        clocks = model.clock(torch.arange(k, device=device) / k)
        context = initial
        for h in range(1, HORIZON + 1):
            noise = torch.randn((len(context), D), device=device, generator=rng)
            generated = model.sample(context, noise, k, clocks)
            assert torch.isfinite(generated).all() and (generated.abs() <= 3).all()
            if h in bases:
                true_context = clean[:, h - 1:h - 1 + CONTEXT].repeat_interleave(MEMBERS, dim=0)
                teacher = generated if h == 1 else model.sample(true_context, noise, k, clocks)
                for name, delta in (("teacher", teacher - true_context[:, -1]),
                                    ("self", generated - context[:, -1])):
                    normal, zeros = normal_fraction(
                        delta.reshape(CASES, MEMBERS, NB, BALL_DIM), bases[h][:, None])
                    emit("model_geometry", seed, arm=arm, k=k, h=h, context=name,
                         normal=normal, tangent=1 - normal, zeros=zeros)
            context = shift(context, generated)
            if h not in HORIZONS:
                continue
            score = energy_score(generated.reshape(CASES, MEMBERS, NB, BALL_DIM),
                                 clean_balls[:, CONTEXT - 1 + h])
            drift = nearest(generated, bank)[0].double().mean().item()
            emit("rollout", seed, arm=arm, k=k, h=h, rollout_nn=drift, real_nn=real_nn[h],
                 ratio=drift / real_nn[h], es=score, skill=1 - score / reference[h]["climatology"],
                 perfect_skill=1 - score / reference[h]["perfect"])
    emit("done", seed, arm=arm, seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "probe", "evaluate"))
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.width = WIDTH
    args.updates = UPDATES
    args.probe_updates = PROBE_UPDATES
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.action == "evaluate":
        check_metrics()
    {"train": train, "probe": probe, "evaluate": evaluate}[args.action](args, device)


if __name__ == "__main__":
    main()
